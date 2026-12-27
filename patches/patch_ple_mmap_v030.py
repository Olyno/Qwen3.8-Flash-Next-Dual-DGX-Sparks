#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 MiaAI Lab (https://x.com/MiaAI_lab)
"""PLE mmap offload overlay for the vLLM v0.32.0 lane (v030 lane, PLE_OFFLOAD).

v0.32's PLE CPU offload parks the n-gram table in pinned anonymous host
memory (~32 GiB/node). This overlay reroutes the pinned-host embedding class
to a file-backed table (VLLM_PLE_MMAP_DIR) read over ATS and persisted across
launches, so a restart skips the multi-hundred-second re-gather. v0.32 split
the implementation: models/qwen4_exp/common/ngram_embedding.py holds the real
Qwen4ExpPLEPinnedHostEmbedding (the overlay target) and the nvidia module is
a thin wrapper whose load_weights tracks shard completion for the commit.
Both files are patched and mounted. The subclass keeps v0.32's native
supports_prefetch, so the mmap table gets the side-stream prefetch for free;
the redundant _row_bytes/_block_d plumbing the v0.30 overlay added itself is
now stock and only the mmap branch is layered on.

Inputs:  <dir>/orig/ngram_common.py and <dir>/orig/ngram_nvidia.py
         (start.sh extracts both from the image)
Outputs: <dir>/ple_common_v032.py and <dir>/ple_nvidia_v032.py
argv[1] overrides the base dir (used by the test); default
patches/v030_ple.

VLLM_PLE_MMAP_DIR  directory for the persistent tables (unset = pinned host)
VLLM_PLE_MMAP_ADVICE madvise advice for the mapping (default 1 = MADV_RANDOM).
    Nonzero also arms the read-side hygiene set: POSIX_FADV_RANDOM on a
    dedicated read fd for the table, taken before any gather read. 0 disables
    the whole set (kill-switch). A reused table is NOT pre-faulted at boot:
    with the page cache evicted, a full-table populate re-reads ~48 GiB from
    disk and stalls the boot for tens of minutes, which defeats the reuse
    path; rows fault in on demand instead (decode measured not fault-bound).
    Idea credit: NVIDIA/flare-local-inference (Apache-2.0), commit 5dd6769
    ignition/preparation/host_memory.py (readahead probe: a 256 MiB read under
    default advice retained 8 MiB, under RANDOM 0); idea-level, own implementation.
VLLM_PLE_STAGED_LOOKUP (default 0) host-gathers each batch's rows through a
    pinned staging buffer and H2Ds them, so the GPU never dereferences the
    file-backed mapping (faulting it through UVM, and reading wrong bytes under
    reclaim pressure). Per-replay staging hangs off CudaGraphManager.run_fullgraph,
    the one host hook a FULL graph replay still passes through; start_prefetch
    only stages on eager/prefill steps and returns untouched under capture.
    Off keeps the device kernel and is byte-identical to the stock path.
VLLM_PLE_PREFILL_PREFETCH (default 0) reads each eager prefill chunk's
    distinct n-gram rows from the table fd through a host thread pool before
    the gather reads them (VLLM_PLE_PREFETCH_THREADS, clamped to [1, 32],
    default 16). The gather is disk-latency-bound on cold rows: the table
    serves 19.8 MB/s at queue depth 1 and 358 MB/s at 32 threads, so the
    depth is the whole problem. Prefill only -- a captured forward, a decode
    step, a table without a file-backed fd or a knob left off returns before
    any host work, and any failure logs once and leaves the serial warm path
    in charge. No pinned memory, no stream, no device synchronisation. It
    rides the advice hook above, so VLLM_PLE_MMAP_ADVICE=0 (the page-cache
    kill switch) removes it too.

The eager prefetch hook (start_prefetch) additionally warms the page-cache
pages of each batch's rows through coalesced preads planned by
_ple_gather_plan (offset-sorted rows, same-page / near-gap rows folded into
one range) -- design credit NVIDIA/flare-local-inference (Apache-2.0)
helios/src/engram/reader.rs:437-490, idea-level, own implementation. With the
staged lookup on, those same preads keep their payload instead of discarding
it.
"""
import ast
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _ple_gather_plan(offsets, row_bytes, page_size=4096):
    """Sort row file offsets and coalesce rows whose pages run together.

    Rows sharing a 4KiB page, or separated by a gap smaller than one page,
    fold into one read range; duplicate offsets fold trivially. Returns
    [(start, length, [row_index, ...])] ordered by ascending start and
    non-overlapping, each range covering every row it lists; row_index is
    the position in the input list. Pure -- stdlib only -- so it unit-tests
    offline (tests/test_ple_gather_coalesce.py). Design credit:
    NVIDIA/flare-local-inference helios/src/engram/reader.rs coalesced
    reader (idea-level, own implementation).
    """
    if row_bytes <= 0:
        raise ValueError("row_bytes must be positive")
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    plan = []
    for i in sorted(range(len(offsets)), key=lambda i: (offsets[i], i)):
        start = offsets[i]
        end = start + row_bytes
        if plan:
            prev = plan[-1]
            same_page = start // page_size == (prev[1] - 1) // page_size
            if same_page or start - prev[1] < page_size:
                if end > prev[1]:
                    prev[1] = end
                prev[2].append(i)
                continue
        plan.append([start, end, [i]])
    return [(start, end - start, rows) for start, end, rows in plan]


STAGED_HELPERS = '''_PLE_STAGE_READ_MAX = 1 << 23  # 8 MiB per staged pread into the scratch buffer

_PLE_LOOKUP_PATHS_LOGGED: set[str] = set()


def _ple_staged_lookup_enabled() -> bool:
    """VLLM_PLE_STAGED_LOOKUP: gather PLE rows through a pinned staging buffer.

    Off by default -- the device kernel keeps reading the file-backed mapping
    over ATS. On, the host preads each batch's rows into pinned memory and
    copies them to the device, so the GPU never dereferences the mapping.
    """
    value = os.environ.get("VLLM_PLE_STAGED_LOOKUP", "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _ple_replay_lane() -> bool:
    """Whether the configured cudagraph mode has FULL graphs to hook.

    The per-replay staging call hangs off CudaGraphManager.run_fullgraph, so
    only a mode with FULL graphs can feed decode rows; anything else must
    keep the device kernel.
    """
    try:
        mode = get_current_vllm_config().compilation_config.cudagraph_mode
    except Exception:
        return False
    return "FULL" in str(getattr(mode, "name", mode)).upper()


def _ple_byte_view(buffer):
    """Flat writable byte view of a contiguous buffer (tensor view or bytearray)."""
    view = memoryview(buffer)
    if view.format != "B" or view.ndim != 1:
        view = view.cast("B")
    return view


def _ple_scatter_read(
    fd, stage_view, scratch_view, rows, start, offsets, slots, row_bytes
):
    """Read one coalesced row group into scratch and scatter it into stage."""
    length = offsets[rows[-1]] + row_bytes - start
    got = os.preadv(fd, [scratch_view[:length]], start)
    if got != length:
        raise OSError(
            f"PLE staged lookup: short read at {start}: {got}/{length} bytes"
        )
    for row in rows:
        src = offsets[row] - start
        dst = slots[row] * row_bytes
        stage_view[dst : dst + row_bytes] = scratch_view[src : src + row_bytes]


def _ple_stage_rows(
    fd, ids, row_bytes, vocab_start, vocab_end, stage, scratch,
    read_max=_PLE_STAGE_READ_MAX,
):
    """Gather one batch's PLE rows into ``stage``, in ids order.

    ``ids`` is the flat row-id sequence of the batch. In-shard ids are read
    from the table fd in file-offset order (``_ple_gather_plan`` coalesces
    neighbouring rows), at most ``read_max`` bytes per pread through
    ``scratch``, and scattered back to their ids-order slots. Ids outside
    ``[vocab_start, vocab_end)`` are zero-filled -- the same semantics as
    the masked load in ``_lookup_ple_rows_from_host_addr_kernel``.
    ``stage`` and ``scratch`` are writable contiguous byte buffers (numpy
    views of pinned CPU tensors in the embedding, bytearrays in tests).

    Host-side only. The caller must first drain the previous step's H2D out
    of ``stage``: the blocking ids D2H before this call is that barrier.
    """
    zero = bytes(row_bytes)
    stage_view = _ple_byte_view(stage)
    scratch_view = _ple_byte_view(scratch)
    if len(scratch_view) < row_bytes:
        raise ValueError("PLE staging scratch is smaller than one row")
    read_max = max(row_bytes, min(read_max, len(scratch_view)))
    offsets = []
    slots = []
    for slot, value in enumerate(ids):
        if vocab_start <= value < vocab_end:
            offsets.append((value - vocab_start) * row_bytes)
            slots.append(slot)
        else:
            begin = slot * row_bytes
            stage_view[begin : begin + row_bytes] = zero
    for start, _length, rows in _ple_gather_plan(offsets, row_bytes):
        group = []
        group_start = start
        for row in rows:
            offset = offsets[row]
            if group and offset + row_bytes - group_start > read_max:
                _ple_scatter_read(
                    fd, stage_view, scratch_view, group, group_start,
                    offsets, slots, row_bytes,
                )
                group = []
                group_start = offset
            group.append(row)
        if group:
            _ple_scatter_read(
                fd, stage_view, scratch_view, group, group_start,
                offsets, slots, row_bytes,
            )
    return len(ids)

'''

PREFETCH_HELPERS = '''_PLE_PREFETCH_LOG: set[tuple] = set()
_PLE_PREFETCH_POOL = None
_PLE_PREFETCH_POOL_THREADS = 0
_PLE_PREFETCH_LOCK = threading.Lock()
_PLE_PREFETCH_THREADS_MAX = 32
_PLE_PREFETCH_SCRATCH = 1 << 18  # 256 KiB per reader, reused across ranges
_PLE_PREFETCH_BUFFERS = threading.local()
_PLE_MINCORE = None
_PLE_MINCORE_MISSING = False


def _ple_prefill_prefetch_enabled() -> bool:
    """VLLM_PLE_PREFILL_PREFETCH: touch a prefill chunk's rows from the host.

    Off by default -- the gather faults the rows in page by page. On, the
    distinct rows of each eager prefill chunk are read from the table fd
    through a host thread pool before the gather reads them, so the disk
    sees queue depth instead of one 4 KiB page at a time.
    """
    value = os.environ.get("VLLM_PLE_PREFILL_PREFETCH", "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _ple_prefetch_threads() -> int:
    """VLLM_PLE_PREFETCH_THREADS: host readers, clamped to [1, 32].

    The table measures 19.8 MB/s at queue depth 1 and 358 MB/s at 32, so the
    depth is the whole knob. Measured on a 13k cold prompt: 16 readers 51.85 s
    against 32 readers 12.17 s, with major faults collapsing 98,132 -> 13,578,
    so 32 is the default and the clamp ceiling.
    """
    try:
        threads = int(os.environ.get("VLLM_PLE_PREFETCH_THREADS", "32"))
    except ValueError:
        threads = 32
    return max(1, min(threads, _PLE_PREFETCH_THREADS_MAX))


def _ple_prefetch_pool():
    """The process-wide reader pool, rebuilt when the thread knob changes."""
    global _PLE_PREFETCH_POOL, _PLE_PREFETCH_POOL_THREADS
    threads = _ple_prefetch_threads()
    pool = _PLE_PREFETCH_POOL
    if pool is not None and _PLE_PREFETCH_POOL_THREADS == threads:
        return pool, threads
    with _PLE_PREFETCH_LOCK:
        if _PLE_PREFETCH_POOL is None or _PLE_PREFETCH_POOL_THREADS != threads:
            if _PLE_PREFETCH_POOL is not None:
                _PLE_PREFETCH_POOL.shutdown(wait=False)
            _PLE_PREFETCH_POOL = ThreadPoolExecutor(
                max_workers=threads, thread_name_prefix="ple-prefetch"
            )
            _PLE_PREFETCH_POOL_THREADS = threads
        return _PLE_PREFETCH_POOL, threads


def _ple_prefill_step() -> bool:
    """Whether this forward carries prefill requests.

    A decode step must stay untouched, and the one prefill signal that costs
    nothing is the step's attention metadata: vLLM sets num_prefills on it,
    chunked prefill included. Anything unreadable -- a profiling batch, a
    layout without that metadata -- reads as decode.
    """
    try:
        attn_metadata = get_forward_context().attn_metadata
    except Exception:
        return False
    groups = (
        attn_metadata
        if isinstance(attn_metadata, (list, tuple))
        else (attn_metadata,)
    )
    for group in groups:
        if not isinstance(group, dict):
            continue
        for metadata in group.values():
            if getattr(metadata, "num_prefills", 0) > 0:
                return True
    return False


def _ple_prefetch_rows(ids, lo: int, hi: int) -> list:
    """The distinct table rows an id sequence references, ascending.

    Ids outside [lo, hi) belong to another ETP shard and are not read; a
    repeated id is one row, so the disk sees each row once per chunk.
    """
    rows = set()
    for value in set(ids):
        if lo <= value < hi:
            rows.add(value - lo)
    return sorted(rows)


def _ple_mincore():
    """libc's mincore, resolved once; None when the platform lacks it."""
    global _PLE_MINCORE, _PLE_MINCORE_MISSING
    if _PLE_MINCORE is None and not _PLE_MINCORE_MISSING:
        try:
            _PLE_MINCORE = ctypes.CDLL("libc.so.6", use_errno=True).mincore
        except Exception:
            _PLE_MINCORE_MISSING = True
    return _PLE_MINCORE


def _ple_resident_pages(addr: int, length: int) -> bool:
    """Whether every page of [addr, addr + length) is in the page cache.

    One mincore syscall over the mapping's own pages, bitmap sized to them.
    False when the probe is unavailable or the range is unmapped, so
    residency only ever skips work -- it never changes what the gather reads.
    """
    if not addr or length <= 0:
        return False
    mincore = _ple_mincore()
    if mincore is None:
        return False
    page = mmap.PAGESIZE
    start = addr - addr % page
    span = (addr + length - start + page - 1) // page * page
    pages = span // page
    vector = (ctypes.c_ubyte * pages)()
    if mincore(ctypes.c_void_p(start), ctypes.c_size_t(span), vector):
        return False
    return all(vector[index] & 1 for index in range(pages))


def _ple_scratch(size: int):
    """A writable byte view of at least ``size`` bytes, per reader thread."""
    view = getattr(_PLE_PREFETCH_BUFFERS, "view", None)
    if view is None or len(view) < size:
        view = memoryview(bytearray(size))
        _PLE_PREFETCH_BUFFERS.view = view
    return view


def _ple_prefetch_slice(
    fd, part, table_addr: int, row_bytes: int, scratch: int
) -> None:
    """Read one slice of planned ranges into the page cache, skipping hits.

    The payload is discarded: what the gather needs is the page-cache entry.
    A short read stops its range -- the gather falls back to its own fault.
    """
    view = _ple_scratch(max(scratch, row_bytes))
    for start, length in part:
        if _ple_resident_pages(table_addr + start, length):
            continue
        done = 0
        while done < length:
            want = min(len(view), length - done)
            got = os.preadv(fd, [view[:want]], start + done)
            if got <= 0:
                break
            done += got


def _ple_split_ranges(ranges, parts: int) -> list:
    """Split ordered ranges into at most ``parts`` contiguous slices."""
    if not ranges:
        return []
    if parts <= 1 or len(ranges) <= 1:
        return [ranges]
    size = max(1, -(-len(ranges) // parts))
    return [ranges[index : index + size] for index in range(0, len(ranges), size)]


def _ple_prefetch_ranges(rows, row_bytes: int) -> list:
    """The (start, length) table reads for ``rows``, coalesced by page."""
    offsets = [row * row_bytes for row in rows]
    return [
        (start, length)
        for start, length, _rows in _ple_gather_plan(offsets, row_bytes)
    ]


def _ple_prefetch_table(fd, ranges, table_addr: int, row_bytes: int) -> int:
    """Touch every range from the reader pool; return the slices dispatched.

    Blocks until every slice finished, so the caller can rely on the pages
    being in cache before it enqueues the gather. Host threads only: no
    pinned memory, no stream, no device synchronisation.
    """
    pool, threads = _ple_prefetch_pool()
    pending = [
        pool.submit(
            _ple_prefetch_slice,
            fd,
            part,
            table_addr,
            row_bytes,
            _PLE_PREFETCH_SCRATCH,
        )
        for part in _ple_split_ranges(ranges, threads)
    ]
    error = None
    for future in pending:
        try:
            future.result()
        except Exception as exc:  # every slice ends before we fall back
            if error is None:
                error = exc
    if error is not None:
        raise error
    return len(pending)

'''

HELPERS = (
    inspect.getsource(_ple_gather_plan)
    + "\n\n"
    + '''@triton.jit
def _lookup_ple_rows_from_host_addr_kernel(
    weight_addr,
    ids_ptr,
    output_ptr,
    row_bytes,
    tp_vocab_start,
    tp_vocab_end,
    BLOCK_B: tl.constexpr,
):
    weight_ptr = weight_addr.to(tl.pointer_type(tl.uint8))
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_B)
    store_mask = offsets < row_bytes
    values = tl.load(
        weight_ptr + local_idx * row_bytes + offsets,
        mask=store_mask & in_range,
        other=0,
    )
    tl.store(output_ptr + row_id * row_bytes + offsets, values, mask=store_mask)


_PLE_MMAP_FORMAT = "ple-mmap-v2-content"


def _ple_advice_value() -> int:
    """VLLM_PLE_MMAP_ADVICE: madvise advice number; 0 disables all hygiene."""
    try:
        return int(os.environ.get("VLLM_PLE_MMAP_ADVICE", "1"))
    except ValueError:
        return 1


def _ple_mmap_sidecar(path: str) -> str:
    return os.path.splitext(path)[0] + ".json"


def _ple_fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ple_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint metadata key: {key}")
        result[key] = value
    return result


def _ple_checkpoint_root() -> str:
    config = get_current_vllm_config()
    model_config = config.model_config
    model = str(model_config.model_weights or model_config.model)
    if os.path.isdir(model):
        return os.path.realpath(model)
    from huggingface_hub import try_to_load_from_cache

    for filename in ("model.safetensors.index.json", "model.safetensors"):
        cached = try_to_load_from_cache(
            model, filename, revision=model_config.revision,
            cache_dir=config.load_config.download_dir,
        )
        if isinstance(cached, str):
            # Keep the snapshot directory, not the symlink's blobs directory.
            return os.path.abspath(os.path.dirname(cached))
    raise ValueError(
        f"no local safetensors checkpoint for {model}@{model_config.revision}"
    )


def _ple_checkpoint_identity(prefix: str) -> dict:
    """Hash actual PLE payload ranges, never a path or a claimed manifest hash."""
    try:
        root = _ple_checkpoint_root()

        def canonical(name: str) -> str:
            for head in (
                "language_model.model.",
                "model.language_model.",
                "language_model.",
                "model.",
            ):
                if name.startswith(head):
                    return name[len(head) :]
            return name

        canon_prefix = canonical(prefix)
        canon_parent = canon_prefix.rsplit(".", 1)[0]
        canon_aux = {
            canon_parent + ".layer_multipliers",
            canon_parent + ".ngram_heads_offsets",
            canon_parent + ".ngram_heads_vocab_sizes",
        }

        def relevant(name):
            canon = canonical(name)
            return canon.startswith(canon_prefix + ".") or canon in canon_aux

        index_path = os.path.join(root, "model.safetensors.index.json")
        indexed = os.path.isfile(index_path)
        shards = {}
        if indexed:
            with open(index_path) as handle:
                weight_map = json.load(
                    handle, object_pairs_hook=_ple_json_object
                )["weight_map"]
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("empty or invalid safetensors weight_map")
            for name, filename in weight_map.items():
                if not isinstance(filename, str) or not filename.endswith(".safetensors"):
                    raise ValueError(f"invalid shard path for {name}")
                if relevant(name):
                    shards.setdefault(filename, set()).add(name)
        else:
            shards = {
                name: set() for name in os.listdir(root)
                if name.endswith(".safetensors")
            }
        records = {}
        payload_bytes = 0
        for filename, expected in sorted(shards.items()):
            path = os.path.join(root, filename)
            if os.path.commonpath((root, os.path.abspath(path))) != root:
                raise ValueError(f"checkpoint shard escapes model directory: {filename}")
            with open(path, "rb", buffering=0) as handle:
                before = os.fstat(handle.fileno())
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                raw_size = handle.read(8)
                if len(raw_size) != 8:
                    raise ValueError(f"truncated safetensors header: {filename}")
                size = int.from_bytes(raw_size, "little")
                if not 2 <= size <= min(100_000_000, before.st_size - 8):
                    raise ValueError(f"invalid safetensors header length: {filename}")
                header = json.loads(
                    handle.read(size), object_pairs_hook=_ple_json_object
                )
                if not isinstance(header, dict):
                    raise ValueError(f"invalid safetensors header: {filename}")
                selected = {
                    name: info for name, info in header.items()
                    if name != "__metadata__" and relevant(name)
                }
                if indexed and set(selected) != expected:
                    raise ValueError(f"PLE index/header mismatch: {filename}")
                ranges = []
                for name, info in selected.items():
                    shape, dtype = info["shape"], info["dtype"]
                    start, end = info["data_offsets"]
                    widths = {
                        "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1,
                        "F8_E5M2": 1, "F8_E4M3FN": 1, "F8_E8M0": 1,
                        "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
                        "I32": 4, "U32": 4, "F32": 4,
                        "I64": 8, "U64": 8, "F64": 8,
                    }
                    if not isinstance(shape, list) or dtype not in widths:
                        raise ValueError(f"invalid PLE shape/dtype: {name}")
                    nbytes = widths[dtype]
                    for dim in shape:
                        if type(dim) is not int or dim < 0:
                            raise ValueError(f"invalid PLE dimension: {name}")
                        nbytes *= dim
                    if (
                        type(start) is not int or type(end) is not int
                        or not 0 <= start <= end <= before.st_size - 8 - size
                        or end - start != nbytes
                    ):
                        raise ValueError(f"invalid/truncated PLE payload: {name}")
                    ranges.append((start, end, name, dtype, shape))
                previous_end = 0
                for start, end, name, dtype, shape in sorted(ranges):
                    if start < previous_end or name in records:
                        raise ValueError(f"overlapping/duplicate PLE payload: {name}")
                    previous_end = end
                    handle.seek(8 + size + start)
                    digest = hashlib.sha256()
                    remaining = end - start
                    while remaining:
                        offset = handle.tell()
                        block = handle.read(min(8 << 20, remaining))
                        if not block:
                            raise ValueError(f"truncated PLE payload: {name}")
                        digest.update(block)
                        remaining -= len(block)
                        # Clean source pages must not become a second resident table.
                        os.posix_fadvise(
                            handle.fileno(), offset, len(block), os.POSIX_FADV_DONTNEED
                        )
                        del block
                    payload_bytes += end - start
                    records[name] = {
                        "name": name, "dtype": dtype, "shape": shape,
                        "sha256": digest.hexdigest(),
                    }
                after = os.fstat(handle.fileno())
                if (
                    before.st_size, before.st_mtime_ns, before.st_ctime_ns
                ) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    raise ValueError(f"checkpoint changed while hashing: {filename}")
        if not any(
            (canon := canonical(name)).startswith(canon_prefix + ".shard_")
            and canon.endswith(".weight")
            or canon == canon_prefix + ".weight"
            for name in records
        ):
            raise ValueError(f"no PLE weight payloads for {prefix}")
        content = json.dumps(
            [records[name] for name in sorted(records)],
            sort_keys=True, separators=(",", ":"),
        ).encode()
        logger.info(
            "PLE %s: verified SHA-256 of %d payload bytes in %d tensors",
            prefix, payload_bytes, len(records),
        )
        return {
            "checkpoint": root,
            "payload_sha256": hashlib.sha256(content).hexdigest(),
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"PLE {prefix}: cannot verify checkpoint content; refusing mmap "
            f"reuse or pinned-memory fallback: {exc}"
        ) from exc


def _ple_mmap_location(prefix: str, rank: int) -> tuple[str, dict] | None:
    root = os.environ.get("VLLM_PLE_MMAP_DIR", "").strip()
    if not root:
        return None
    identity = _ple_checkpoint_identity(prefix)
    identity.update(rank=rank, world_size=get_etp_group().world_size)
    key = os.path.basename(identity["checkpoint"])
    os.makedirs(root, exist_ok=True)
    name = f"{prefix.replace('/', '_')}.{key[:12]}.etp{rank}.bin"
    return os.path.join(root, name), identity


def _ple_mmap_fingerprint(identity: dict, shape: tuple[int, int], dtype) -> dict:
    return {
        "format": _PLE_MMAP_FORMAT,
        **identity,
        "shape": list(shape),
        "dtype": str(dtype),
    }


def _ple_mmap_matches(path: str, fingerprint: dict, nbytes: int) -> bool:
    try:
        with open(_ple_mmap_sidecar(path)) as handle:
            stored = json.load(handle)
        return stored == fingerprint and os.path.getsize(path) == nbytes
    except (OSError, ValueError) as exc:
        if os.path.exists(_ple_mmap_sidecar(path)):
            logger.warning("PLE %s: invalid cache metadata; rebuilding (%s)", path, exc)
        return False


def _ple_mmap_open(
    path: str, shape: tuple[int, int], dtype, fingerprint: dict
) -> tuple[torch.Tensor, bool, int]:
    nbytes = shape[0] * shape[1] * dtype.itemsize
    ready = _ple_mmap_matches(path, fingerprint, nbytes)
    if not ready:
        sidecar = _ple_mmap_sidecar(path)
        if os.path.exists(sidecar):
            os.unlink(sidecar)
            _ple_fsync_dir(os.path.dirname(path))
        # Truncate to zero first ("wb") so rebuilding never faults in old
        # cold 4 KiB blocks for read-for-ownership (measured 19.8 MB/s QD=1
        # on an existing 48 GiB table vs >4 GB/s on fresh extents).
        with open(path, "wb") as handle:
            handle.truncate(nbytes)
    # Unified-memory page-cache hygiene (one switch, VLLM_PLE_MMAP_ADVICE;
    # idea credit NVIDIA/flare-local-inference@5dd6769 host_memory.py).
    # FADV_RANDOM on a dedicated read-only fd before any gather read: under
    # default advice the kernel reads ahead around the sparse n-gram rows
    # and that readahead comes out of the same pool the GPU allocates from
    # on GB10. The fd stays open for the table's lifetime so the eager-path
    # warm reads reuse it. Apply MADV_RANDOM now when reusing a ready table;
    # when rebuilding, defer it until commit_mmap_table() so sequential
    # shard writes do not take random-advice fault penalties.
    read_fd = os.open(path, os.O_RDONLY)
    advice = _ple_advice_value()
    if advice and ready:
        os.posix_fadvise(read_fd, 0, nbytes, os.POSIX_FADV_RANDOM)
    raw = torch.from_file(path, shared=True, size=nbytes, dtype=torch.uint8)
    if advice and ready:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        start = raw.data_ptr() & ~(mmap.PAGESIZE - 1)
        length = raw.data_ptr() + nbytes - start
        rc = libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(length), advice)
        logger.info("PLE mmap %s: madvise(%d) rc=%d", path, advice, rc)
    return raw.view(dtype).view(*shape), ready, read_fd


def _ple_mmap_commit(path: str, weight: torch.Tensor, fingerprint: dict) -> None:
    nbytes = weight.numel() * weight.element_size()
    start = weight.data_ptr() & ~(mmap.PAGESIZE - 1)
    length = weight.data_ptr() + nbytes - start
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.msync(ctypes.c_void_p(start), ctypes.c_size_t(length), 4):
        raise OSError(ctypes.get_errno(), f"msync failed for {path}")
    advice = _ple_advice_value()
    if advice:
        rc = libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(length), advice)
        logger.info("PLE mmap %s: madvise(%d) rc=%d", path, advice, rc)
    sidecar = _ple_mmap_sidecar(path)
    with open(sidecar + ".tmp", "w") as handle:
        json.dump(fingerprint, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(sidecar + ".tmp", sidecar)
    _ple_fsync_dir(os.path.dirname(path))

'''
    + "\n\n"
    + STAGED_HELPERS
    + "\n"
    + PREFETCH_HELPERS
)

STAGED_INIT_TAIL = '''        self._num_ngram_heads = num_ngram_heads
        self._output_dim = num_ngram_heads * self.embedding_dim
        self._prefill_prefetch_on = (
            self._mmap_path is not None and _ple_prefill_prefetch_enabled()
        )
        if _ple_prefill_prefetch_enabled() and self._mmap_path is None:
            logger.warning(
                "PLE %s: prefill prefetch not armed (the table has no "
                "file-backed mapping); nothing to prefetch",
                prefix,
            )
        self._staged_lookup = (
            self._mmap_path is not None
            and _ple_staged_lookup_enabled()
            and _ple_replay_lane()
            and self.etp_data_parallel_size == 1
            and self._prefetch_rows > 0
        )
        self._stage_buffer: torch.Tensor | None = None
        self._stage_scratch: torch.Tensor | None = None
        if self._mmap_path is not None and _ple_staged_lookup_enabled():
            if not _ple_replay_lane():
                logger.warning(
                    "PLE %s: staged lookup not armed (the cudagraph mode has "
                    "no FULL graphs to hook); the device kernel reads the "
                    "mapping",
                    self._mmap_path,
                )
            elif self.etp_data_parallel_size != 1 or self._prefetch_rows <= 0:
                logger.warning(
                    "PLE %s: staged lookup not armed (ETP spans DP or no "
                    "prefetch rows); the device kernel reads the mapping",
                    self._mmap_path,
                )
        if (
            self._mmap_path is not None
            and self._mmap_path not in _PLE_LOOKUP_PATHS_LOGGED
        ):
            _PLE_LOOKUP_PATHS_LOGGED.add(self._mmap_path)
            logger.info(
                "PLE mmap lookup path: %s",
                "staged pinned gather"
                if self._staged_lookup
                else "device kernel over ATS",
            )
        if self._staged_lookup:
            # Allocated up front: a graph capture must not create streams or
            # allocate buffers. max_total_tokens * heads rows at row_bytes is
            # the hard per-step bound (8192 * 16 * 160 bytes = 20 MiB).
            self._stage_buffer = torch.empty(
                self._prefetch_rows * self._num_ngram_heads,
                self._row_bytes,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
            )
            self._stage_scratch = torch.empty(
                _PLE_STAGE_READ_MAX, dtype=torch.uint8, device="cpu",
                pin_memory=True
            )
            self._prefetch_stream = torch.cuda.Stream(device=self._lookup_device)
            # Zeros, not empty: the capture-time forward reads this buffer
            # before the first replay stages real rows, and finite dummy
            # embeddings keep NaN/Inf out of the capture pass.
            self._prefetch_buffer = torch.zeros(
                self._prefetch_rows,
                self._num_ngram_heads,
                self.embedding_dim,
                dtype=self.weight.dtype,
                device=self._lookup_device,
            )
'''

STAGED_METHODS = '''    _PLE_MMAP_WARM_MAX = 1 << 23

    def _ple_mmap_warm(self, ids: torch.Tensor) -> None:
        """Gather or warm this batch's rows through coalesced host preads.

        Off (default): warm the page-cache pages the rows live on so the
        ATS gather inside _lookup hits resident pages; the payload is
        discarded. On (VLLM_PLE_STAGED_LOOKUP): keep the payload -- read
        every row into the pinned staging buffer in ids order, zero-fill
        ids this ETP rank does not own, and let _lookup copy the buffer to
        the device. The GPU then never dereferences the file-backed
        mapping, so a fault or a reclaim cannot change the bytes it reads.

        Ranges over _PLE_MMAP_WARM_MAX are skipped in the warm-only path;
        the staged path splits them instead, since a skipped range would
        leave stale rows in the output. With VLLM_PLE_PREFILL_PREFETCH a
        prefill chunk's rows are touched in parallel first and the serial
        warm below is skipped; a decode step never reaches that branch.
        """
        if torch.cuda.is_current_stream_capturing():
            # Host reads cannot run under capture: the ids D2H needs a
            # stream sync, which capture forbids, and a capture-time gather
            # could only feed capture-time rows to every replay.
            return
        if self._staged_lookup:
            self._stage_rows(ids.reshape(-1).to("cpu"))
            return
        values = ids.reshape(-1).to("cpu").tolist()
        if self._ple_prefill_touch(values):
            # The pool already touched this chunk's rows; the serial warm
            # would only read them again.
            return
        row_bytes = self._row_bytes
        lo = self.shard_indices.org_vocab_start_index
        hi = self.shard_indices.org_vocab_end_index
        offsets = [(v - lo) * row_bytes for v in values if lo <= v < hi]
        if not offsets:
            return
        for start, length, _rows in _ple_gather_plan(offsets, row_bytes):
            if length > self._PLE_MMAP_WARM_MAX:
                continue
            try:
                os.pread(self._mmap_fd, length, start)
            except OSError:
                return

    def disable_staged_lookup(self, reason: str) -> None:
        """Fall back to the device kernel for this table."""
        if self._staged_lookup:
            logger.warning(
                "PLE %s: staged lookup disabled (%s); the device kernel "
                "reads the file-backed mapping",
                self._mmap_path,
                reason,
            )
        self._staged_lookup = False

    def _stage_rows(self, ids_cpu: torch.Tensor) -> int:
        """Gather this batch's rows into the pinned staging buffer.

        ``ids_cpu`` must come from a blocking D2H on the current stream:
        that copy drains the stream past the previous step's H2D out of
        this single pinned region, which is what makes reusing it safe.
        """
        stage = self._stage_buffer
        scratch = self._stage_scratch
        if stage is None or scratch is None or self._mmap_fd is None:
            raise RuntimeError("PLE staged lookup has no staging buffers")
        return _ple_stage_rows(
            self._mmap_fd,
            ids_cpu.reshape(-1).tolist(),
            self._row_bytes,
            self.shard_indices.org_vocab_start_index,
            self.shard_indices.org_vocab_end_index,
            stage.numpy(),
            scratch.numpy(),
        )

    def _upload_staged(
        self, rows: int, output: torch.Tensor | None = None
    ) -> None:
        """Copy pinned staged rows into the device lookup target.

        Non-blocking H2D on the current stream. The next staging step's
        blocking ids D2H orders after it, so the pinned source is not
        overwritten while the copy is in flight.
        """
        stage = self._stage_buffer
        if stage is None:
            raise RuntimeError("PLE staged lookup has no staging buffer")
        if rows > stage.shape[0]:
            raise RuntimeError(
                f"PLE staged lookup holds {stage.shape[0]} rows, but the "
                f"batch needs {rows}"
            )
        if output is None:
            prefetch = self._prefetch_buffer
            if prefetch is None:
                raise RuntimeError("PLE staged lookup has no prefetch buffer")
            output = prefetch[: rows // self._num_ngram_heads]
        output.view(torch.uint8).reshape(-1).copy_(
            stage[:rows].reshape(-1), non_blocking=True
        )

    def stage_rows_to_device(self, ids: torch.Tensor) -> None:
        """Stage device-computed ids and upload them to the prefetch buffer.

        The blocking ids D2H here is the load-bearing barrier: it cannot
        pass the previous step's H2D out of the same pinned staging buffer,
        so the host may overwrite that buffer for this step.
        """
        self._stage_rows(ids.reshape(-1).to("cpu"))
        self._upload_staged(ids.numel())

    def can_stage(self, num_tokens: int) -> bool:
        """Whether the staging buffers cover a captured batch of this size."""
        stage = self._stage_buffer
        prefetch = self._prefetch_buffer
        if stage is None or prefetch is None or self._mmap_fd is None:
            return False
        return (
            num_tokens > 0
            and num_tokens * self._num_ngram_heads <= stage.shape[0]
            and num_tokens <= prefetch.shape[0]
        )
'''

PREFETCH_METHODS = '''    def _ple_prefill_touch(self, ids: list) -> bool:
        """Touch this prefill chunk's rows from a host thread pool.

        VLLM_PLE_PREFILL_PREFETCH (default off). A cold prefill pays the
        table's gather one 4 KiB page at a time at queue depth 1; spreading
        the chunk's distinct rows over the reader pool turns that into the
        measured multi-queue bandwidth (19.8 MB/s at depth 1, 358 MB/s at
        32 threads). Rows this ETP rank does not own are not read, and a
        row already in the page cache is skipped.

        ``ids`` is the batch's flat id list, already on the host because the
        caller's warm path needed it, so this path adds no device copy.

        Prefill only. A captured forward, a decode step, a table without a
        backing fd, a knob left off -- each returns False and leaves the
        serial warm path untouched. Failures do the same, after one warning.
        Host threads only: no pinned memory, no stream, no device sync.
        """
        if not self._prefill_prefetch_on or self._mmap_fd is None:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        try:
            if not _ple_prefill_step():
                return False
            rows = _ple_prefetch_rows(
                ids,
                self.shard_indices.org_vocab_start_index,
                self.shard_indices.org_vocab_end_index,
            )
            if not rows:
                return False
            ranges = _ple_prefetch_ranges(rows, self._row_bytes)
            slices = _ple_prefetch_table(
                self._mmap_fd,
                ranges,
                self.weight.data_ptr(),
                self._row_bytes,
            )
        except Exception as exc:
            if (self._mmap_path, "error") not in _PLE_PREFETCH_LOG:
                _PLE_PREFETCH_LOG.add((self._mmap_path, "error"))
                logger.warning(
                    "PLE %s: prefill prefetch fell back to the serial warm "
                    "path (%s)",
                    self._mmap_path,
                    exc,
                )
            return False
        if (self._mmap_path, "engaged") not in _PLE_PREFETCH_LOG:
            _PLE_PREFETCH_LOG.add((self._mmap_path, "engaged"))
            logger.info(
                "PLE %s: prefill prefetch touched %d rows in %d ranges "
                "(%d slices)",
                self._mmap_path,
                len(rows),
                len(ranges),
                slices,
            )
        return True

'''

EDITS_COMMON = [
    (
        "from abc import ABC, abstractmethod\n",
        "import ctypes\nimport hashlib\nimport json\nimport os\n"
        "from abc import ABC, abstractmethod\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from vllm.config import get_current_vllm_config\n",
    ),
    (
        "    def process_weights_after_loading(self, layer: nn.Module) -> None:\n"
        "        \"\"\"Bind embedding views to the final table storage.\"\"\"\n"
        "        if (\n"
        "            isinstance(layer, Qwen4ExpPLEPinnedHostEmbedding)\n"
        "            and is_weights_pre_processed()\n"
        "        ):\n",
        "    def process_weights_after_loading(self, layer: nn.Module) -> None:\n"
        "        \"\"\"Bind embedding views to the final table storage.\"\"\"\n"
        "        commit = getattr(layer, \"commit_mmap_table\", None)\n"
        "        if commit is not None:\n"
        "            commit()\n"
        "        if (\n"
        "            isinstance(layer, Qwen4ExpPLEPinnedHostEmbedding)\n"
        "            and is_weights_pre_processed()\n"
        "            and getattr(layer, \"_mmap_path\", None) is None\n"
        "        ):\n",
    ),
    (
        "class Qwen4ExpPLEPinnedHostEmbedding(Qwen4ExpPLEEmbedding):\n",
        HELPERS.lstrip("\n") + "\nclass Qwen4ExpPLEPinnedHostEmbedding(Qwen4ExpPLEEmbedding):\n",
    ),
    (
        "        if not is_uva_available():\n"
        "            raise RuntimeError(\"Engram CPU offload requires UVA support\")\n",
        "        location = _ple_mmap_location(prefix, get_etp_group().rank_in_group)\n"
        "        self._mmap_path, self._mmap_identity = location or (None, None)\n"
        "        self._mmap_ready = False\n"
        "        self._mmap_fd: int | None = None\n"
        "        self._mmap_shards: set[int] = set()\n"
        "        if self._mmap_path is None and not is_uva_available():\n"
        "            raise RuntimeError(\"Engram CPU offload requires UVA support\")\n",
    ),
    (
        "        if not self.weight.is_meta:\n"
        "            self._uva_weight = current_platform.get_accelerator_view_from_cpu_tensor(\n"
        "                self.weight\n"
        "            )\n"
        "        self._prefetch_stream: torch.cuda.Stream | None = None\n",
        "        if self._mmap_path is None:\n"
        "            if not self.weight.is_meta:\n"
        "                self._uva_weight = current_platform.get_accelerator_view_from_cpu_tensor(\n"
        "                    self.weight\n"
        "                )\n"
        "            else:\n"
        "                self._uva_weight = None\n"
        "        else:\n"
        "            self._uva_weight = None\n"
        "            logger.info(\n"
        "                \"PLE %s: %s file-backed table %s (%.2f GiB), read over ATS\",\n"
        "                prefix,\n"
        "                \"reused\" if self._mmap_ready else \"building\",\n"
        "                self._mmap_path,\n"
        "                self.weight.numel() * self.weight.element_size() / 2**30,\n"
        "            )\n"
        "        self._lookup_device = (\n"
        "            torch.device(\"cuda\", torch.cuda.current_device())\n"
        "            if self._uva_weight is None\n"
        "            else self._uva_weight.device\n"
        "        )\n"
        "        self._row_bytes = self.embedding_dim * self.weight.element_size()\n"
        "        self._block_d = triton.next_power_of_2(self._row_bytes)\n"
        "        self._prefetch_stream: torch.cuda.Stream | None = None\n"
        "        self._block_b = triton.next_power_of_2(self._row_bytes)\n",
    ),
    (
        "                    self._prefetch_stream = torch.cuda.Stream(\n"
        "                        device=self._uva_weight.device\n"
        "                    )\n"
        "                    buffer = torch.empty(\n"
        "                        self._prefetch_rows,\n"
        "                        self._num_ngram_heads,\n"
        "                        self.embedding_dim,\n"
        "                        dtype=self.embedding_method.lookup_dtype(self),\n"
        "                        device=self._uva_weight.device,\n"
        "                    )\n",
        "                    self._prefetch_stream = torch.cuda.Stream(\n"
        "                        device=self._lookup_device\n"
        "                    )\n"
        "                    buffer = torch.empty(\n"
        "                        self._prefetch_rows,\n"
        "                        self._num_ngram_heads,\n"
        "                        self.embedding_dim,\n"
        "                        dtype=self.embedding_method.lookup_dtype(self),\n"
        "                        device=self._lookup_device,\n"
        "                    )\n",
    ),
    (
        "        table = _registered_host_table(num_embeddings, embedding_dim, dtype)\n",
        "        if self._mmap_path is not None:\n"
        "            self._mmap_fingerprint = _ple_mmap_fingerprint(\n"
        "                self._mmap_identity, (num_embeddings, embedding_dim), dtype\n"
        "            )\n"
        "            weight, self._mmap_ready, self._mmap_fd = _ple_mmap_open(\n"
        "                self._mmap_path,\n"
        "                (num_embeddings, embedding_dim),\n"
        "                dtype,\n"
        "                self._mmap_fingerprint,\n"
        "            )\n"
        "            return weight\n"
        "        table = _registered_host_table(num_embeddings, embedding_dim, dtype)\n",
    ),
    (
        "        self._num_ngram_heads = num_ngram_heads\n"
        "        self._output_dim = num_ngram_heads * self.embedding_dim\n",
        STAGED_INIT_TAIL,
    ),
    (
        "    def _lookup(\n        self,\n        input_ids: torch.Tensor,\n",
        "    def commit_mmap_table(self) -> None:\n"
        "        if self._mmap_path is None or self._mmap_ready:\n"
        "            return\n"
        "        expected = getattr(self, \"_mmap_expected_shards\", None)\n"
        "        if expected is None or len(self._mmap_shards) != expected:\n"
        "            logger.warning(\n"
        "                \"PLE %s: loaded %d/%s shards, table not persisted\",\n"
        "                self._mmap_path,\n"
        "                len(self._mmap_shards),\n"
        "                expected,\n"
        "            )\n"
        "            return\n"
        "        _ple_mmap_commit(self._mmap_path, self.weight, self._mmap_fingerprint)\n"
        "        if self._mmap_fd is not None and _ple_advice_value():\n"
        "            nbytes = self.weight.numel() * self.weight.element_size()\n"
        "            os.posix_fadvise(self._mmap_fd, 0, nbytes, os.POSIX_FADV_RANDOM)\n"
        "        self._mmap_ready = True\n"
        "        logger.info(\"PLE %s: built persistent table\", self._mmap_path)\n"
        "\n"
        + STAGED_METHODS
        + "\n"
        + PREFETCH_METHODS
        + "\n"
        "    def _lookup(\n        self,\n        input_ids: torch.Tensor,\n",
    ),
    (
        "    @eager_break_during_capture\n"
        "    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:\n"
        "        \"\"\"Gather ETP IDs and launch their UVA lookup on the side stream.\"\"\"\n"
        "        buffer = self._prefetch_buffer\n",
        "    @eager_break_during_capture\n"
        "    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:\n"
        "        \"\"\"Gather ETP IDs and launch their UVA lookup on the side stream.\"\"\"\n"
        "        if self._staged_lookup and torch.cuda.is_current_stream_capturing():\n"
        "            # The replay hook stages this step's rows. Host work here\n"
        "            # would need a capture-stream sync (illegal under capture)\n"
        "            # and could only feed capture-time rows to every replay.\n"
        "            return\n"
        "        buffer = self._prefetch_buffer\n",
    ),
    (
        "        active_output = buffer[: gathered_ids.shape[0]]\n"
        "        prefetch_stream.wait_stream(torch.cuda.current_stream())\n",
        "        if self._mmap_fd is not None and (\n"
        "            self._staged_lookup or _ple_advice_value()\n"
        "        ):\n"
        "            self._ple_mmap_warm(gathered_ids)\n"
        "        active_output = buffer[: gathered_ids.shape[0]]\n"
        "        prefetch_stream.wait_stream(torch.cuda.current_stream())\n",
    ),
    (
        "        gathered_ids = self._gather_dp_ids(ngram_ids, slot_size)\n"
        "        embeddings = self._lookup(gathered_ids)\n",
        "        gathered_ids = self._gather_dp_ids(ngram_ids, slot_size)\n"
        "        if self._staged_lookup:\n"
        "            self._stage_rows(gathered_ids.reshape(-1).to(\"cpu\"))\n"
        "        embeddings = self._lookup(gathered_ids)\n",
    ),
    (
        "        if flat_ids.numel():\n"
        "            self.embedding_method.lookup_from_pinned(self, flat_ids, output)\n",
        "        if flat_ids.numel():\n"
        "            if self._uva_weight is None:\n"
        "                if self._staged_lookup:\n"
        "                    # The pinned staging buffer already holds this\n"
        "                    # batch's rows (eager warm or the replay hook);\n"
        "                    # never dereference the file-backed mapping.\n"
        "                    self._upload_staged(flat_ids.numel(), output)\n"
        "                    return output\n"
        "                _lookup_ple_rows_from_host_addr_kernel[(flat_ids.numel(),)](\n"
        "                    self.weight.data_ptr(),\n"
        "                    flat_ids,\n"
        "                    output.view(torch.uint8),\n"
        "                    self._row_bytes,\n"
        "                    self.shard_indices.org_vocab_start_index,\n"
        "                    self.shard_indices.org_vocab_end_index,\n"
        "                    BLOCK_B=self._block_b,\n"
        "                )\n"
        "                return output\n"
        "            self.embedding_method.lookup_from_pinned(self, flat_ids, output)\n",
    ),
    (
        "        prefetch_stream = self._prefetch_stream\n"
        "        if prefetch_stream is None:\n"
        "            raise RuntimeError(\"pinned PLE finalize requires a prior "
        "start_prefetch\")\n"
        "        torch.cuda.current_stream().wait_stream(prefetch_stream)\n",
        "        prefetch_stream = self._prefetch_stream\n"
        "        if prefetch_stream is None:\n"
        "            raise RuntimeError(\"pinned PLE finalize requires a prior "
        "start_prefetch\")\n"
        "        if not (self._staged_lookup\n"
        "                and torch.cuda.is_current_stream_capturing()):\n"
        "            # Under capture nothing was enqueued on the side stream (the\n"
        "            # staged path returns early); waiting there would bind the\n"
        "            # graph to an uncaptured stream and invalidate the capture.\n"
        "            torch.cuda.current_stream().wait_stream(prefetch_stream)\n",
    ),
]

STAGED_NVIDIA_HOOK = '''_STAGED_LAYERS: list = []
_STAGED_HOOK_INSTALLED = False


def _install_staged_lookup_hook(quiet: bool = False) -> bool:
    """Wrap CudaGraphManager.run_fullgraph with the per-replay staging call.

    The base-class method is wrapped, so ModelCudaGraphManager inherits the
    hook without another core file mounted. Idempotent, and gated on
    VLLM_PLE_STAGED_LOOKUP: off, it returns False and leaves vLLM's class
    untouched. Failures leave the staged path disarmed (the caller falls
    back to the device kernel) instead of risking stale rows. quiet
    suppresses the import-failure warning for the module-import attempt,
    which the layer constructor retries once all vLLM modules are loaded.
    """
    global _STAGED_HOOK_INSTALLED
    if not _ple_staged_lookup_enabled():
        return False
    if _STAGED_HOOK_INSTALLED:
        return True
    try:
        import vllm.v1.worker.gpu.cudagraph_utils as cudagraph_utils

        CudaGraphManager = cudagraph_utils.CudaGraphManager
        target_cls = getattr(cudagraph_utils, "ModelCudaGraphManager", None)
    except Exception as exc:
        if not quiet:
            logger.warning(
                "PLE staged lookup disabled: cannot import CudaGraphManager (%s)",
                exc,
            )
        return False
    original = getattr(CudaGraphManager, "run_fullgraph", None)
    if original is None:
        logger.warning(
            "PLE staged lookup disabled: CudaGraphManager.run_fullgraph is "
            "missing"
        )
        return False
    if getattr(original, "_ple_staged_lookup_hook", False):
        _STAGED_HOOK_INSTALLED = True
        return True

    @functools.wraps(original)
    def run_fullgraph(self, desc):
        # The speculator's manager inherits this method too; only the
        # target's graphs consume the PLE rows. layer.stage_registered
        # ignores token counts this model never captured, so a layout
        # without ModelCudaGraphManager only costs a no-op walk.
        if target_cls is None or isinstance(self, target_cls):
            for ref in list(_STAGED_LAYERS):
                layer = ref()
                if layer is not None:
                    layer.stage_registered(desc.num_tokens)
        return original(self, desc)

    run_fullgraph._ple_staged_lookup_hook = True
    CudaGraphManager.run_fullgraph = run_fullgraph
    _STAGED_HOOK_INSTALLED = True
    logger.info("PLE staged lookup: per-replay staging hook installed")
    return True


def _register_staged_layer(layer) -> bool:
    """Register a layer for per-replay staging, pruning dead references."""
    if not _STAGED_HOOK_INSTALLED:
        return False
    live = [ref for ref in _STAGED_LAYERS if ref() is not None]
    if not any(ref() is layer for ref in live):
        live.append(weakref.ref(layer))
    _STAGED_LAYERS[:] = live
    return True


if _ple_staged_lookup_enabled():
    _install_staged_lookup_hook(quiet=True)'''

STAGED_NVIDIA_INIT = '''        if self.ngram_embedding.supports_prefetch:
            # The side-stream lookup outlives eager-break args, whose
            # graph-pool storage later segments may reuse.
            self._prefetch_ids = torch.empty(
                max_total_tokens, self.ngram_heads, dtype=torch.long
            )
        self._stage_views = None
        self._stage_sizes: set[int] = set()
        if (
            isinstance(self.ngram_embedding, Qwen4ExpPLEPinnedHostEmbedding)
            and getattr(self.ngram_embedding, "_staged_lookup", False)
        ):
            if not self._prefetch_ids.is_cuda:
                self.ngram_embedding.disable_staged_lookup(
                    "the prefetch ids buffer is not on the GPU"
                )
            elif not (
                _STAGED_HOOK_INSTALLED or _install_staged_lookup_hook()
            ):
                self.ngram_embedding.disable_staged_lookup(
                    "the per-replay staging hook is unavailable"
                )
            elif not _register_staged_layer(self):
                self.ngram_embedding.disable_staged_lookup(
                    "the layer could not register for replay staging"
                )
        weight = self.ngram_embedding.weight'''

STAGED_NVIDIA_START = '''        embedding = self.ngram_embedding
        if not embedding.supports_prefetch:
            return
        if getattr(embedding, "_staged_lookup", False):
            if torch.cuda.is_current_stream_capturing():
                # The replay hook gathers this graph's rows. Host work here
                # would need a capture-stream sync (illegal under capture)
                # and could only feed capture-time rows to every replay.
                if not _STAGED_HOOK_INSTALLED:
                    raise RuntimeError(
                        "PLE staged lookup: the replay hook is not installed"
                    )
                if (
                    self._stageable_views(
                        input_ids, query_start_loc, ngram_context
                    )
                    and input_ids.numel() <= self._prefetch_ids.shape[0]
                    and embedding.can_stage(input_ids.numel())
                ):
                    self._remember_stage_views(
                        input_ids, query_start_loc, ngram_context
                    )
                    return
                embedding.disable_staged_lookup(
                    "the captured inputs are outside the staging assumptions"
                )
        ngram_ids = self.compute_ngram_ids('''

STAGED_NVIDIA_METHODS = '''    @staticmethod
    def _stageable_views(
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> bool:
        """Whether the captured views match the replay staging assumptions."""
        return (
            input_ids.dim() == 1
            and input_ids.numel() > 0
            and input_ids.is_contiguous()
            and query_start_loc.is_contiguous()
            and query_start_loc.numel() >= 2
            and ngram_context.dim() == 2
            and ngram_context.is_contiguous()
        )

    def _remember_stage_views(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> None:
        """Keep the widest captured static buffers for replay staging.

        The runner rewrites these buffers in place before each replay, so
        holding the capture-time views (not their contents) is what lets
        the host recompute ids for the current step.
        """
        cached = self._stage_views
        if cached is None or input_ids.numel() > cached[0].numel():
            self._stage_views = (input_ids, query_start_loc, ngram_context)
        self._stage_sizes.add(input_ids.numel())

    def stage_registered(self, num_tokens: int) -> None:
        """Stage one FULL-graph replay's rows from the captured views.

        Runs before the graph replay on the caller's stream: ids D2H, host
        gather into pinned memory, H2D into the prefetch buffer, replay.
        Token counts this model never captured (the speculator's graphs)
        are ignored: a target graph always replays a captured descriptor,
        so skipping cannot leave a consuming graph with stale rows.
        """
        embedding = self.ngram_embedding
        if not getattr(embedding, "_staged_lookup", False):
            return
        views = self._stage_views
        if views is None or num_tokens not in self._stage_sizes:
            return
        input_ids, query_start_loc, ngram_context = views
        if not 0 < num_tokens <= input_ids.numel():
            raise RuntimeError(
                f"PLE staged lookup: replay needs {num_tokens} tokens, the "
                f"captured views hold {input_ids.numel()}"
            )
        if num_tokens > self._prefetch_ids.shape[0]:
            raise RuntimeError(
                f"PLE staged lookup: {num_tokens} tokens exceed the "
                f"{self._prefetch_ids.shape[0]}-row prefetch buffer"
            )
        ids = self.compute_ngram_ids(
            input_ids[:num_tokens],
            query_start_loc,
            ngram_context,
            output=self._prefetch_ids[:num_tokens],
        )
        embedding.stage_rows_to_device(ids)

'''

EDITS_NVIDIA = [
    (
        "from collections.abc import Iterable\n\nimport torch\n",
        "import functools\nimport weakref\n"
        "from collections.abc import Iterable\n\nimport torch\n",
    ),
    (
        "    Qwen4ExpPLEUnquantizedEmbeddingMethod,\n"
        ")\n"
        "from ..common.ops.ple import ple_ngram_ids\n",
        "    Qwen4ExpPLEUnquantizedEmbeddingMethod,\n"
        "    _ple_staged_lookup_enabled,\n"
        ")\n"
        "from ..common.ops.ple import ple_ngram_ids\n",
    ),
    (
        "class Qwen4ExpNGramEmbedding(nn.Module):\n",
        STAGED_NVIDIA_HOOK
        + "\n\n\n"
        "class Qwen4ExpNGramEmbedding(nn.Module):\n",
    ),
    (
        "        if self.ngram_embedding.supports_prefetch:\n"
        "            # The side-stream lookup outlives eager-break args, whose\n"
        "            # graph-pool storage later segments may reuse.\n"
        "            self._prefetch_ids = torch.empty(\n"
        "                max_total_tokens, self.ngram_heads, dtype=torch.long\n"
        "            )\n"
        "        weight = self.ngram_embedding.weight\n",
        STAGED_NVIDIA_INIT + "\n",
    ),
    (
        "        embedding = self.ngram_embedding\n"
        "        if not embedding.supports_prefetch:\n"
        "            return\n"
        "        ngram_ids = self.compute_ngram_ids(\n",
        STAGED_NVIDIA_START + "\n",
    ),
    (
        "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
        "        \"\"\"Load hash buffers and checkpoint-split embedding rows.\"\"\"\n",
        STAGED_NVIDIA_METHODS
        + "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
        "        \"\"\"Load hash buffers and checkpoint-split embedding rows.\"\"\"\n",
    ),
    (
        "                    parameter.weight_loader(\n"
        "                        parameter,\n"
        "                        loaded_weight,\n"
        "                        checkpoint_start=checkpoint_start,\n"
        "                    )\n",
        "                    if (\n"
        "                        suffix == \"weight\"\n"
        "                        and getattr(embedding, \"_mmap_path\", None) is not None\n"
        "                    ):\n"
        "                        embedding._mmap_shards.add(shard_index)\n"
        "                        embedding._mmap_expected_shards = (\n"
        "                            embedding.org_vocab_size + shard_size - 1\n"
        "                        ) // shard_size\n"
        "                    if not (\n"
        "                        suffix == \"weight\"\n"
        "                        and getattr(embedding, \"_mmap_ready\", False)\n"
        "                    ):\n"
        "                        parameter.weight_loader(\n"
        "                            parameter,\n"
        "                            loaded_weight,\n"
        "                            checkpoint_start=checkpoint_start,\n"
        "                        )\n",
    ),
]


def patch(src: str, edits, name: str) -> str:
    if "_PLE_MMAP_FORMAT" in src:
        sys.exit(f"{name}: orig is already patched")
    for i, (old, new) in enumerate(edits):
        count = src.count(old)
        if count != 1:
            sys.exit(f"{name}: anchor {i} not unique/missing (count={count}):\n{old[:180]}")
        src = src.replace(old, new)
    try:
        ast.parse(src)
    except SyntaxError as exc:
        sys.exit(f"{name}: patched source does not parse: {exc}")
    return src


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "v030_ple")
    jobs = (
        ("orig/ngram_common.py", "ple_common_v032.py", EDITS_COMMON,
         "ngram_embedding.py (common)"),
        ("orig/ngram_nvidia.py", "ple_nvidia_v032.py", EDITS_NVIDIA,
         "ngram_embedding.py (nvidia)"),
    )
    for orig_rel, out_rel, edits, name in jobs:
        orig = os.path.join(base, orig_rel)
        if not os.path.isfile(orig):
            sys.exit(f"ERROR: missing {orig} (start.sh extracts it from the image)")
        with open(orig) as handle:
            src = patch(handle.read(), edits, name)
        out = os.path.join(base, out_rel)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as handle:
            handle.write(src)
        print(f"patched {out}")


if __name__ == "__main__":
    main()

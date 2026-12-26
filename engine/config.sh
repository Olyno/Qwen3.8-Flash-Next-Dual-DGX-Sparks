# ---------------------------------------------------------------------------
# engine/config.sh — .env (machine truth) + recipes/<RECIPE>.yaml (serving
# truth) + CLI flags -> the environment every later step consumes.
#
# .env carries cluster identity, secrets and model/cache location overrides.
# Recipes own serving settings; MODEL_ID, MODEL_REVISION and MODEL_PATH from
# .env override recipe defaults. Shell values win over .env only for ABLIT
# and HF_TOKEN.
# ---------------------------------------------------------------------------
_CLI_ABLIT="${ABLIT:-}"
_CLI_HF_TOKEN="${HF_TOKEN:-}"
if [[ ! -f .env ]]; then
    err ".env not found. Copy .env.example to .env and edit it.
  cp .env.example .env"
fi

# shellcheck source=.env
source .env
declare -A _MODEL_ENV=()
for knob in MODEL_ID MODEL_REVISION MODEL_PATH; do
    if [[ -v "$knob" ]]; then _MODEL_ENV[$knob]="${!knob}"; fi
done

# Recipe: serving defaults. Default boot is prod (the published Lean model).
RECIPE="${RECIPE:-prod}"
RECIPE_ENV="$(python3 "$SCRIPT_DIR/engine/recipe.py" "$SCRIPT_DIR/recipes" "$RECIPE")" \
    || err "failed to load recipe '$RECIPE'"
eval "$RECIPE_ENV"
# A different repository must not inherit the default repository's commit pin.
if [[ -v _MODEL_ENV[MODEL_ID] && ! -v _MODEL_ENV[MODEL_REVISION] &&
      "${_MODEL_ENV[MODEL_ID]}" != "${MODEL_ID:-}" ]]; then
    MODEL_REVISION=""
fi
for knob in MODEL_ID MODEL_REVISION MODEL_PATH; do
    if [[ -v "_MODEL_ENV[$knob]" ]]; then
        printf -v "$knob" '%s' "${_MODEL_ENV[$knob]}"
    fi
done
unset _MODEL_ENV knob
info "Recipe: recipes/$RECIPE.yaml"

[[ -n "$_CLI_ABLIT" ]] && ABLIT="$_CLI_ABLIT"
ABLIT="${ABLIT:-0}"
[[ "$ABLIT" == "0" || "$ABLIT" == "1" ]] || err "ABLIT must be 0 or 1 (got: '$ABLIT')"
[[ -n "$_CLI_HF_TOKEN" ]] && HF_TOKEN="$_CLI_HF_TOKEN"
HF_TOKEN="${HF_TOKEN:-}"
[[ -n "$HF_TOKEN" ]] && export HF_TOKEN
ABLIT_MODEL_ID="drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-dual-ablit-house-qsa-L3-47"
ABLIT_PAGE="https://huggingface.co/${ABLIT_MODEL_ID}"

# Topology: NODES in .env picks single vs dual. Everything downstream keys off
# NNODES; TP follows it (one GPU per Spark) unless a recipe pins
# tensor_parallel_size.
NODES="${NODES:-1}"
[[ "$NODES" == "1" || "$NODES" == "2" ]] || err "NODES must be 1 or 2 (got: '$NODES')"
NNODES=$NODES
WORKER_IP="${WORKER_IP:-}"
WORKER_USER="${WORKER_USER:-}"
if [[ "$NNODES" -eq 2 && -z "$WORKER_IP" ]]; then
    err "NODES=2 but WORKER_IP is not set in .env"
fi

# Topology-derived serving defaults — a recipe can still pin any of these.
# Dual-node halves per-rank weights/KV/state: the full checkpoint fits on-GPU
# (no PLE host table in the decode loop), the native 262144 context fits in
# the doubled KV pool, and 8 seqs keeps the MTP verify batch tiny (8*(1+k)
# << max_num_batched_tokens; mtp_block.py re-validates).
if [[ -z "${PLE_OFFLOAD:-}" ]]; then
    [[ "$NNODES" == 2 ]] && PLE_OFFLOAD=false || PLE_OFFLOAD=true
fi
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$([[ "$NNODES" == 2 ]] && echo 262144 || echo 65536)}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-$([[ "$NNODES" == 2 ]] && echo 8 || echo 4)}"

# Validate required variables (recipe or .env must provide them)
for var in HEAD_IP MAX_MODEL_LEN GPU_MEMORY_UTILIZATION MAX_NUM_SEQS \
           MAX_NUM_BATCHED_TOKENS PORT IMAGE \
           MASTER_PORT; do
    if [[ -z "${!var:-}" ]]; then
        err "Required variable $var is not set (checked recipes/$RECIPE.yaml and .env)"
    fi
done
if [[ "$NNODES" -eq 2 ]]; then
    for var in IFACE IB_HCA IB_GID_INDEX; do
        if [[ -z "${!var:-}" ]]; then
            err "Required variable $var is not set (needed for dual-node; checked .env)"
        fi
    done
fi

# Numeric sanity: the YaRN guard below does an arithmetic comparison on MAX_MODEL_LEN
[[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || err "MAX_MODEL_LEN must be a positive integer (got: '$MAX_MODEL_LEN')"
# Per-node overrides — the two nodes may be cross-wired (head port f1 ↔ worker port f0),
# so the connected interface/HCA can have different names on each node.
WORKER_IFACE="${WORKER_IFACE:-${IFACE:-}}"
WORKER_IB_HCA="${WORKER_IB_HCA:-${IB_HCA:-}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8-flash-next}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-$NNODES}"
[[ "$TENSOR_PARALLEL_SIZE" == "$NNODES" ]] || err "tensor_parallel_size=$TENSOR_PARALLEL_SIZE but NODES=$NNODES (one GPU per Spark — fix the recipe pin or NODES)"
ENABLE_EXPERT_PARALLEL="${ENABLE_EXPERT_PARALLEL:-true}"
MTP_NUM_SPECULATIVE_TOKENS="${MTP_NUM_SPECULATIVE_TOKENS:-3}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"   # fp8: native on the v032 lane (vllm#55557 in-image); legacy lane needs
#     patches/patch_qsa_fp8_kv.py (step 4f); auto = bf16
# Optional forced attention block size (--block-size). Empty = engine-derived
# (see scripts/mtp_block.py). The engine only raises a too-small value, and
# the MTP guard validates ring-capacity legality before weight loading.
ATTENTION_BLOCK_SIZE="${ATTENTION_BLOCK_SIZE:-}"
[[ -z "$ATTENTION_BLOCK_SIZE" || "$ATTENTION_BLOCK_SIZE" =~ ^[1-9][0-9]*$ ]] || err "attention_block_size must be a positive integer (got: '$ATTENTION_BLOCK_SIZE')"
# Optional --max-logprobs override. The engine default caps prompt_logprobs
# at 20; the KL quality gate scores 64-way distributions, so a recipe that
# runs the gate pins 64 here.
MAX_LOGPROBS="${MAX_LOGPROBS:-}"
[[ -z "$MAX_LOGPROBS" || "$MAX_LOGPROBS" =~ ^[1-9][0-9]*$ ]] || err "max_logprobs must be a positive integer (got: '$MAX_LOGPROBS')"
# dtype of the GDN recurrent (SSM) state. The checkpoint asks for float32; the
# fused GDN kernel also accepts bfloat16 (FUSED_GDN_STATE_DTYPES in
# qwen_gdn_linear_attn.py). BF16 halves the ~0.23 GB per sequence the state
# costs to read and write every step, and halves the mamba page, which lets
# vLLM pick a smaller attention block. Empty keeps the checkpoint's float32.
MAMBA_SSM_CACHE_DTYPE="${MAMBA_SSM_CACHE_DTYPE:-}"
# PLE_OFFLOAD default is topology-derived in the NODES block above.

# Vision MLP intermediate_size=4304 is not divisible by 16 after TP split (4304/2=2152).
# NVFP4 kernels require input features % 16 == 0, so replicate the encoder on each GPU.
MM_ENCODER_TP_MODE="${MM_ENCODER_TP_MODE:-data}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"
# MoE backend overrides (v0.36 kernel config). Empty = vLLM auto per quant type.
# flashinfer_b12x only supports NVFP4, so with our mixed checkpoint the FP8
# block-scale draft experts must be pinned separately (DRAFT_MOE_BACKEND=auto).
MOE_BACKEND="${MOE_BACKEND:-}"
DRAFT_MOE_BACKEND="${DRAFT_MOE_BACKEND:-}"
# Optional --gdn-prefill-backend (flag shipped by vllm#55715):
# flashinfer pins the FlashInfer CuTe-DSL chunk_gated_delta_rule GDN prefill
# kernel (its gate was widened to SM12x), triton forces the stock FLA path.
# Empty = vLLM's own resolution (auto), i.e. stock behavior.
GDN_PREFILL_BACKEND="${GDN_PREFILL_BACKEND:-}"
[[ -z "$GDN_PREFILL_BACKEND" || "$GDN_PREFILL_BACKEND" =~ ^(flashinfer|triton|cutedsl)$ ]] || err "gdn_prefill_backend must be flashinfer, triton or cutedsl (got: '$GDN_PREFILL_BACKEND')"
# Optional docker --cpuset-cpus for the vLLM container (both ranks). The GB10
# mixes ten 3.9 GHz Cortex-X925 cores (5-9,15-19) with ten 2.8 GHz A725 cores
# (0-4,10-14); pinning to the X925 set measured +2-3 % at every concurrency in
# the vendor single-Spark recipe. Pure scheduling, no output change. Empty =
# all cores. Verified against /sys cpufreq on the target host.
CPUSET="${CPUSET:-}"
[[ -z "$CPUSET" || "$CPUSET" =~ ^[0-9,-]+$ ]] || err "cpuset must be a CPU list like 5-9,15-19 (got: '$CPUSET')"
# Weight distribution. false (default) = each node keeps its own copy of the
# checkpoint, worker seeded by rsync from the head. true = head exports its
# cache over NFS on ConnectX and the worker mounts it read-only (HF models only).
NFS_SHARE="${NFS_SHARE:-false}"
# Optional: head ConnectX address used as the NFS server (auto-detected from IFACE).
NFS_SERVER_IP="${NFS_SERVER_IP:-}"
# v030 lane: qwen4_exp model-lane selector (key name is historical). The lane
# now targets vLLM v0.36.0 — recipes set v030: true together with the v0.36.0
# image tag (Python 3.14); the legacy qwen3_8_flash_next lane keeps the old image.
V030="${V030:-false}"
SKIP_PLE_PATCH="${SKIP_PLE_PATCH:-false}"
# Draft-only FP8 (E4M3, per-row scale) copy of the MTP drafter's lm_head rows
# (v0.30 lane only, patches/patch_mtp_draft_vocab_v030.py --fp8): quantizes the
# reduced draft-vocab slice when MTP_DRAFT_VOCAB is set, else the full shard.
# The target keeps its BF16 head for verify, so emitted tokens are unchanged.
FP8_DRAFT_HEAD="${FP8_DRAFT_HEAD:-false}"
# FP8 (E4M3, per-row scale) copy of the TARGET lm_head (v0.30 lane only,
# patches/patch_target_head_fp8_v030.py): after weights load the full
# 248,320-row BF16 head is replaced by an FP8 copy, roughly halving the
# per-step head read. Values: 1/true (marlin, then w8a8), marlin, w8a8;
# false/0/off disables. Lossy in the last logits bit and this head feeds
# sampling and verification, so the KL yardstick gates it.
TARGET_HEAD_FP8="${TARGET_HEAD_FP8:-false}"
# Fused multi-step MTP draft metadata for QSA (v0.30 lane only,
# patches/patch_qsa_fused_draft_v030.py): the QSA metadata builder opts into
# the speculator's in-place update between draft steps instead of a full
# attention-metadata rebuild per step (vllm#58449 port). Needs k > 1.
QSA_FUSED_DRAFT="${QSA_FUSED_DRAFT:-false}"
# Clamp QSA pre-indexer RoPE positions into the cos/sin table (v0.30 lane
# only, patches/patch_qsa_rope_clamp_v030.py): stock reads cos_sin[pos]
# unchecked, and CUDA-graph warmup dummy positions can index past the table
# (IMA on SM121/GB10).
QSA_ROPE_CLAMP="${QSA_ROPE_CLAMP:-false}"
# Adaptive MTP draft depth (v0.30 lane only,
# patches/patch_mtp_adaptive_depth.py): the V2 speculator truncates the
# per-step draft chain once the draft head's own survival product (running
# product of per-step top-token probs, batch mean) drops below
# MTP_ADAPTIVE_DEPTH_THRESHOLD. k is per-step uniform, target verification is
# unchanged. Needs k > 1.
MTP_ADAPTIVE_DEPTH="${MTP_ADAPTIVE_DEPTH:-false}"
MTP_ADAPTIVE_DEPTH_THRESHOLD="${MTP_ADAPTIVE_DEPTH_THRESHOLD:-0.5}"
# VLLM_MTP_ADAPTIVE_DEBUG=1 in the container: rate-limited logging of the
# recorded per-step probs / survival products / widths (see the patcher).
MTP_ADAPTIVE_DEBUG="${MTP_ADAPTIVE_DEBUG:-false}"
# Skip the MTP drafter's discarded prefill computation (v0.30 lane only,
# patches/patch_mtp_prefix_skip.py): during draft prefill only each
# sequence's last row feeds the first draft token, so the drafter's sparse
# MoE block and final HC mixer run on just those tail rows and the other
# prompt rows are skipped. Attention stays full width — every prompt row's
# K/V populates the drafter's own KV cache that the decode draft steps
# read. A first-prefill parity self-check pins each stage to stock unless
# the tail-windowed outputs are bit-identical (see the patcher docstring).
MTP_SKIP_PREFIX="${MTP_SKIP_PREFIX:-false}"
# posix_fadvise(DONTNEED) on each checkpoint shard right after the loader
# consumes it (v0.30 lane only, patches/patch_load_drop_cache_v030.py): keeps
# the page cache one shard deep during the load on unified memory.
LOAD_DROP_CACHE="${LOAD_DROP_CACHE:-false}"

# Weight loader. This checkpoint holds ~300k tensors (weight + weight_scale +
# weight_scale_2 + input_scale per expert per layer), so the per-tensor path
# costs ~2.4 ms each: 727 s of a 12-minute boot, against a disk that reads at
# 3.4 GB/s. fastsafetensors copies whole shards on the device; runai_streamer
# parallelises the host reads. Both ship in the image.
LOAD_FORMAT="${LOAD_FORMAT:-safetensors}"
[[ "$LOAD_FORMAT" =~ ^(safetensors|fastsafetensors|runai_streamer)$ ]] || err "load_format must be safetensors, fastsafetensors or runai_streamer (got '$LOAD_FORMAT')"

# runai_streamer read threads and its buffer ceiling in MiB. More threads read
# faster but buffer more in RAM, which on a unified-memory device competes with
# the weights; memory_limit is the guard that a bulk-copying loader lacked.
LOAD_CONCURRENCY="${LOAD_CONCURRENCY:-}"
LOAD_MEMORY_LIMIT="${LOAD_MEMORY_LIMIT:-}"
[[ -z "$LOAD_CONCURRENCY" || "$LOAD_CONCURRENCY" =~ ^[0-9]+$ ]] || err "load_concurrency must be an integer (got '$LOAD_CONCURRENCY')"
[[ -z "$LOAD_MEMORY_LIMIT" || "$LOAD_MEMORY_LIMIT" =~ ^-?[0-9]+$ ]] || err "load_memory_limit must be an integer (got '$LOAD_MEMORY_LIMIT')"
[[ -z "$LOAD_CONCURRENCY$LOAD_MEMORY_LIMIT" || "$LOAD_FORMAT" == "runai_streamer" ]] || err "load_concurrency/load_memory_limit only apply to load_format: runai_streamer"
# NVFP4 per-channel activation hooks (v0.30 lane only, debug tooling,
# patches/patch_nvfp4_act_hooks.py): captures per-channel absmax of every
# MoE layer's gate_up/down_proj inputs. Only fires with moe_backend:
# emulation — the fused NVFP4 kernels never materialize the intermediate, so
# the overlay is inert on any other backend.
NVFP4_ACT_HOOKS="${NVFP4_ACT_HOOKS:-false}"
# Free-list block-id sort (v0.30 lane only, patches/free_block_sort/):
# FreeKVCacheBlockQueue.append_n sorts freed blocks by block_id so KV
# offload/prefetch DMA sees address-sequential blocks (vllm#31371).
FREE_BLOCK_SORT="${FREE_BLOCK_SORT:-false}"
# Equal-width chunked prefill (v0.32 lane only,
# patches/patch_chunk_equal_split.py): when a prefill must be split under
# long_prefill_token_threshold, cut ceil(N/cap) equal chunks instead of
# cap-sized chunks plus a stub tail — a 5,000-token prompt at cap 4,800 becomes
# 2500+2500, not 4800+200. Same cap and same step count; the tail step is no
# longer near-empty. Idea credit: Niko1221/Strata (MIT), chunk policy #41.
CHUNK_EQUAL_SPLIT="${CHUNK_EQUAL_SPLIT:-false}"
# Speculative-decode round trace (v0.32 lane only,
# patches/patch_spec_trace.py): measurement-only JSONL, one line per
# draft/verify round (scheduled drafts, accepted, wall ms). Off = no file,
# no timings, no syncs. VLLM_SPEC_TRACE sets the in-container output path.
SPEC_TRACE="${SPEC_TRACE:-false}"
# Copy-based draft proposer (v0.32 lane only,
# patches/patch_copy_proposer.py): each draft step scans the request's own
# committed tokens for the rightmost longest suffix match (8..32 tokens) and
# proposes that match's continuation in place of the MTP draft chain when a
# match exists. Lossless: target verification is exact, so arbitrary drafts
# only change the acceptance rate. Uses the stock n-gram kernels; host-side
# dispatch only, no device syncs.
COPY_PROPOSER="${COPY_PROPOSER:-false}"
# Adaptive speculative-verify width (v0.32 lane only,
# patches/patch_verify_width.py): the scheduler picks the per-step draft
# verify width (1 / 2 / config k) from a rolling acceptance EMA, with a
# four-step dwell. Only the number of verify rows changes; target
# verification is unchanged. Off = the stock scalar at every site.
VERIFY_WIDTH_ADAPTIVE="${VERIFY_WIDTH_ADAPTIVE:-false}"
# Staged PLE lookup (v0.32 lane, PLE_OFFLOAD only, patches/v030_ple): the
# host gathers each batch's n-gram rows through a pinned staging buffer and
# H2Ds them before the graph replay, so the GPU never dereferences the
# file-backed mmap (UVM faulting, and wrong bytes under reclaim pressure).
# Off = the device kernel reads the mapping over ATS, byte-identical stock.
PLE_STAGED_LOOKUP="${PLE_STAGED_LOOKUP:-false}"
# Prefill PLE row prefetch (v0.32 lane, PLE_OFFLOAD only, patches/v030_ple):
# each eager prefill chunk's distinct n-gram rows are read from the table fd
# through a host thread pool before the gather reads them, so cold rows cost
# queue depth instead of one 4 KiB page at a time (the table measures
# 19.8 MB/s at depth 1, 358 MB/s at 32). Prefill only -- decode and graph
# capture never reach it. Off = on-demand faults, as before.
PLE_PREFILL_PREFETCH="${PLE_PREFILL_PREFETCH:-false}"
# Auto follows the mmap path; explicit true still requires offload below.
if [[ "$PLE_PREFILL_PREFETCH" == "auto" ]]; then
    PLE_PREFILL_PREFETCH=false
    if [[ "$V030" == "true" && "$PLE_OFFLOAD" == "true" ]]; then
        PLE_PREFILL_PREFETCH=true
    fi
fi
[[ "$PLE_PREFILL_PREFETCH" == "true" || "$PLE_PREFILL_PREFETCH" == "false" ]] || err "ple_prefill_prefetch must be true, false, or auto"
# Host reader threads for that prefetch (clamped to [1, 32] in the overlay).
PLE_PREFETCH_THREADS="${PLE_PREFETCH_THREADS:-32}"
# Direct GDN prefill output (v0.32 lane only,
# patches/patch_gdn_direct_out.py): pass core_attn_out[:num_actual_tokens]
# to the same flashinfer prefill kernel as its output= buffer and skip the
# stock allocate+copy. Prefill only; same kernel and inputs, so bit parity is
# expected. Ineligible destinations fall back to the stock path.
GDN_DIRECT_OUT="${GDN_DIRECT_OUT:-false}"
[[ "$FP8_DRAFT_HEAD" != "true" || "$V030" == "true" ]] || err "fp8_draft_head is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$TARGET_HEAD_FP8" == "false" || "$TARGET_HEAD_FP8" == "0" || "$TARGET_HEAD_FP8" == "off" || "$TARGET_HEAD_FP8" == "" || "$V030" == "true" ]] || err "target_head_fp8 is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$QSA_FUSED_DRAFT" != "true" || "$V030" == "true" ]] || err "qsa_fused_draft is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$QSA_ROPE_CLAMP" != "true" || "$V030" == "true" ]] || err "qsa_rope_clamp is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$LOAD_DROP_CACHE" != "true" || "$V030" == "true" ]] || err "load_drop_cache is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$NVFP4_ACT_HOOKS" != "true" || "$V030" == "true" ]] || err "nvfp4_act_hooks is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$FREE_BLOCK_SORT" != "true" || "$V030" == "true" ]] || err "free_block_sort is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$CHUNK_EQUAL_SPLIT" != "true" || "$V030" == "true" ]] || err "chunk_equal_split is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$GDN_DIRECT_OUT" != "true" || "$V030" == "true" ]] || err "gdn_direct_out is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$SPEC_TRACE" != "true" || "$V030" == "true" ]] || err "spec_trace is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$SPEC_TRACE" != "true" || "$MTP_NUM_SPECULATIVE_TOKENS" -gt 0 ]] || err "spec_trace needs speculative decoding (mtp_num_speculative_tokens > 0)."
[[ "$COPY_PROPOSER" != "true" || "$V030" == "true" ]] || err "copy_proposer is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$COPY_PROPOSER" != "true" || "$MTP_NUM_SPECULATIVE_TOKENS" -gt 0 ]] || err "copy_proposer needs speculative decoding (mtp_num_speculative_tokens > 0)."
[[ "$COPY_PROPOSER" != "true" || "$MTP_ADAPTIVE_DEPTH" != "true" ]] || err "copy_proposer and mtp_adaptive_depth both overlay v1/worker/gpu/model_runner.py - pick one."
[[ "$VERIFY_WIDTH_ADAPTIVE" != "true" || "$V030" == "true" ]] || err "verify_width_adaptive is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$VERIFY_WIDTH_ADAPTIVE" != "true" || "$MTP_NUM_SPECULATIVE_TOKENS" -gt 0 ]] || err "verify_width_adaptive needs speculative decoding (mtp_num_speculative_tokens > 0)."
[[ "$VERIFY_WIDTH_ADAPTIVE" != "true" || "$MTP_ADAPTIVE_DEPTH" != "true" ]] || err "verify_width_adaptive and mtp_adaptive_depth both target the speculative verify width; mtp_adaptive_depth is inert on this lane (its per-step truncation never reaches the scheduler's published width), so enable verify_width_adaptive instead."
[[ "$VERIFY_WIDTH_ADAPTIVE" != "true" || "$CHUNK_EQUAL_SPLIT" != "true" ]] || err "verify_width_adaptive and chunk_equal_split both overlay v1/core/sched/scheduler.py - pick one."
[[ "$PLE_STAGED_LOOKUP" != "true" || "$V030" == "true" ]] || err "ple_staged_lookup is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$PLE_STAGED_LOOKUP" != "true" || "$PLE_OFFLOAD" == "true" ]] || err "ple_staged_lookup needs ple_offload: it only applies to the file-backed mmap table."
[[ "$PLE_PREFILL_PREFETCH" != "true" || "$V030" == "true" ]] || err "ple_prefill_prefetch is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$PLE_PREFILL_PREFETCH" != "true" || "$PLE_OFFLOAD" == "true" ]] || err "ple_prefill_prefetch needs ple_offload: it only applies to the file-backed mmap table."
[[ "$PLE_PREFETCH_THREADS" =~ ^[0-9]+$ ]] || err "ple_prefetch_threads must be an integer (got: '$PLE_PREFETCH_THREADS')"
[[ "$MTP_ADAPTIVE_DEPTH" != "true" || "$V030" == "true" ]] || err "mtp_adaptive_depth is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$MTP_SKIP_PREFIX" != "true" || "$V030" == "true" ]] || err "mtp_skip_prefix is only supported on the vLLM 0.32 lane (v030: true)."
[[ "$MTP_SKIP_PREFIX" != "true" || "${FP8_DENSE:-false}" != "true" ]] || err "mtp_skip_prefix and fp8_dense both overlay qwen4_exp/nvidia/mtp.py - pick one."
[[ "$MTP_SKIP_PREFIX" != "true" || "$MTP_NUM_SPECULATIVE_TOKENS" -gt 0 ]] || err "mtp_skip_prefix needs speculative decoding (mtp_num_speculative_tokens > 0)."
[[ "$MTP_ADAPTIVE_DEPTH" != "true" || "$MTP_NUM_SPECULATIVE_TOKENS" -gt 1 ]] || err "mtp_adaptive_depth needs mtp_num_speculative_tokens > 1 (k <= 1 has no chain to truncate)."
[[ "$MTP_ADAPTIVE_DEPTH_THRESHOLD" =~ ^0(\.[0-9]+)?$|^1(\.0+)?$ ]] || err "mtp_adaptive_depth_threshold must be in [0, 1] (got: '$MTP_ADAPTIVE_DEPTH_THRESHOLD')"
[[ -z "$GDN_PREFILL_BACKEND" || "$V030" == "true" ]] || err "gdn_prefill_backend is only supported on the vLLM 0.32 lane (v030: true)."
# FP8-dense hybrid checkpoint (NVFP4 experts + FP8 per-channel dense projections,
# built by scripts/fp8dense/make_fp8_dense_checkpoint.py). Needs the vLLM overlay
# patches in overlays/fp8dense (bind-mounted, no image rebuild).
FP8_DENSE="${FP8_DENSE:-false}"
FP8_DENSE_MODEL_ID="${FP8_DENSE_MODEL_ID:-MiaAI-Lab/Qwen3.8-Flash-Next-NVFP4-FP8dense}"
if [[ "$FP8_DENSE" == "true" ]]; then
    DO_DOWNLOAD_DEFAULT=false   # local-only checkpoint, never on the Hub
    case "$FP8_DENSE_MODEL_ID" in
        ~*|/*)  # local directory: serve it through the model_path bind-mount
                [[ -z "${MODEL_PATH:-}" ]] || err "model_path and fp8_dense are mutually exclusive"
                MODEL_PATH="${FP8_DENSE_MODEL_ID/#\~/$HOME}"
                FP8_DENSE_LOCAL=1 ;;
        *)      MODEL_ID="$FP8_DENSE_MODEL_ID" ;;
    esac
fi

# Local checkpoint (recipe model_path): served via bind-mount at /model,
# never downloaded. MODEL_ID becomes a display name only.
MODEL_PATH="${MODEL_PATH:-}"
if [[ -n "$MODEL_PATH" ]]; then
    [[ "$NFS_SHARE" == "true" ]] && err "model_path and nfs_share are mutually exclusive (NFS shares an HF cache)"
    [[ "$ABLIT" == "1" ]] && err "model_path and ABLIT=1 are mutually exclusive"
    [[ "$FP8_DENSE" == "true" && -z "${FP8_DENSE_LOCAL:-}" ]] && err "model_path and fp8_dense are mutually exclusive"
    MODEL_PATH="${MODEL_PATH/#\~/$HOME}"
    [[ -d "$MODEL_PATH" ]] || err "model_path not found: $MODEL_PATH"
    MODEL_REVISION=""  # Direct checkpoint paths have no HF revision.
    MODEL_ID="${MODEL_ID:-local/$(basename "$MODEL_PATH")}"
    DO_DOWNLOAD_DEFAULT=false
fi

# ABLIT=1 serves the gated Keys house QSA o_proj checkpoint (L3–47).
if [[ "$ABLIT" == "1" ]]; then
    if [[ "$FP8_DENSE" == "true" ]]; then
        warn "ABLIT=1 ignored for checkpoint selection: FP8_DENSE=true (MODEL_ID=$MODEL_ID)"
    else
        MODEL_ID="$ABLIT_MODEL_ID"
        MODEL_REVISION=""
    fi
fi
MODEL_ID="${MODEL_ID:-}"
[[ -n "$MODEL_ID" ]] || err "MODEL_ID is not set (checked recipes/$RECIPE.yaml and .env)"
MODEL_REVISION="${MODEL_REVISION:-}"
[[ -z "$MODEL_REVISION" || "$MODEL_REVISION" =~ ^[0-9a-fA-F]{40}$ ]] || err "model_revision must be a full HF commit SHA (or empty for main)"
# What vLLM gets as its model argument.
MODEL_ARG="$MODEL_ID"
if [[ -n "$MODEL_PATH" ]]; then
    MODEL_ARG="/model"
fi

# Reduced-vocabulary MTP drafting: path to a token-id list from
# scripts/build_draft_vocab.py, or empty to draft over the full 248,320 vocabulary.
# Relative paths resolve against the repo root: the overlay mount below needs an
# absolute host path for docker -v, and `cd $SCRIPT_DIR` alone is not enough for
# callers that pass a path from a different working directory.
MTP_DRAFT_VOCAB="${MTP_DRAFT_VOCAB:-}"
if [[ -n "$MTP_DRAFT_VOCAB" && "$MTP_DRAFT_VOCAB" != /* ]]; then
    MTP_DRAFT_VOCAB="$SCRIPT_DIR/$MTP_DRAFT_VOCAB"
fi
# Custom chat template (e.g. chat_template_cod.jinja for the CoD prior).
# Resolved like MTP_DRAFT_VOCAB; bind-mounted and passed via --chat-template.
CHAT_TEMPLATE="${CHAT_TEMPLATE:-}"
if [[ -n "$CHAT_TEMPLATE" ]]; then
    [[ "$CHAT_TEMPLATE" != /* ]] && CHAT_TEMPLATE="$SCRIPT_DIR/$CHAT_TEMPLATE"
    [[ -f "$CHAT_TEMPLATE" ]] || err "chat_template not found: $CHAT_TEMPLATE"
fi
# QSA Triton launch profile: stock | gb10 | path to JSON from overlays/qsa_gb10/bench_qsa_kernels.py
QSA_PROFILE="${QSA_PROFILE:-stock}"
MTP_DISABLE_BLOCK_DROP="${MTP_DISABLE_BLOCK_DROP:-0}"
MTP_INDEX_SHARE="${MTP_INDEX_SHARE:-false}"
# Pin both boolean values: omission lets vLLM auto-enable async for MTP + mp.
# prod explicitly opts in; false (including the default) disables it.
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-false}"
[[ "$ASYNC_SCHEDULING" == "true" || "$ASYNC_SCHEDULING" == "false" ]] || err "async_scheduling must be true or false (got: '$ASYNC_SCHEDULING')"
# Optional spec-config sampling overrides (empty = vLLM defaults: greedy draft,
# standard rejection). Both are lossless w.r.t. the target distribution.
MTP_DRAFT_SAMPLE_METHOD="${MTP_DRAFT_SAMPLE_METHOD:-}"
MTP_REJECTION_SAMPLE_METHOD="${MTP_REJECTION_SAMPLE_METHOD:-}"
# Optional --long-prefill-token-threshold (empty = vLLM default 0/off).
LONG_PREFILL_TOKEN_THRESHOLD="${LONG_PREFILL_TOKEN_THRESHOLD:-}"
VLLM_QSA_DET_TOPK="${VLLM_QSA_DET_TOPK:-}"
VLLM_MOE_DET_FINALIZE="${VLLM_MOE_DET_FINALIZE:-}"
VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-}"
# Marlin MoE atomic-add (envs.py; marlin_utils.py:610). Only meaningful with
# moe_backend: marlin; empty = container default (0).
VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-}"
# Refuse to launch when another process already holds the GPU (both nodes).
REQUIRE_IDLE_GPU="${REQUIRE_IDLE_GPU:-true}"

# YaRN only makes sense ABOVE the native 262144 context. At or below native,
# rope scaling degrades quality for zero benefit — force it off.
YARN_ENABLE="${YARN_ENABLE:-false}"
if [[ "$YARN_ENABLE" == "true" && "$MAX_MODEL_LEN" -le 262144 ]]; then
    echo "NOTE: MAX_MODEL_LEN=$MAX_MODEL_LEN <= native 262144 — YaRN force-disabled."
    YARN_ENABLE=false
fi

# ---------------------------------------------------------------------------
# Parse CLI flags
# ---------------------------------------------------------------------------
DO_DOWNLOAD="${DO_DOWNLOAD_DEFAULT:-true}"
DO_LAUNCH=true
DO_SYNC=true

for arg in "$@"; do
    case "$arg" in
        --no-download)  DO_DOWNLOAD=false ;;
        --no-launch)    DO_LAUNCH=false ;;
        --launch)       DO_DOWNLOAD=false; DO_SYNC=false ;;
        --nfs)          NFS_SHARE=true ;;
        --no-nfs)       NFS_SHARE=false ;;
        -h|--help)
            echo "Usage: $0 [--no-download] [--no-launch] [--launch] [--nfs|--no-nfs]"
            echo ""
            echo "  (default)      Download weights on head (HF recipes), rsync to worker, launch"
            echo "  --no-download  Skip HF download (weights already cached on head)"
            echo "  --no-launch    Download + sync weights only, don't start vLLM"
            echo "  --launch       Skip download + sync; apply patch and launch"
            echo "  --nfs          Share the head cache over NFS instead of rsync (no worker copy)"
            echo "  --no-nfs       Force rsync distribution even if nfs_share is set"
            echo "  RECIPE=<name>  Boot recipes/<name>.yaml (default: prod; mia = vendor reference)"
            echo "  ABLIT=1        Serve the gated Keys house QSA L3-47 checkpoint"
            echo "                 (accept the Hugging Face terms, then ABLIT=1 ./download.sh)"
            exit 0
            ;;
        *)
            err "Unknown argument: $arg (try --help)"
            ;;
    esac
done

if [[ -n "$MODEL_PATH" && "$NFS_SHARE" == "true" ]]; then
    err "model_path and --nfs are mutually exclusive (NFS shares an HF cache)"
fi

if [[ "$ABLIT" == "1" && "$MODEL_ID" == "$ABLIT_MODEL_ID" ]]; then
    warn "ABLIT=1: serving gated Keys checkpoint ($ABLIT_MODEL_ID)."
    warn "     Safety refusals are removed. MTP, PLE, experts and the chat template stay stock."
    warn "     Compatible ONLY with the nvidia dual-Spark NVFP4 layout (this recipe)."
fi

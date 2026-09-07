#!/usr/bin/env bash
set -Eeuo pipefail

# Own the three local vLLM process groups for one V1 experiment. Every process
# started here is terminated on normal completion, failure, SIGINT, or SIGTERM.
export OPENEVOLVE_ENV="${OPENEVOLVE_ENV:-ai4ai}"
export EVALTREE_ENV="${EVALTREE_ENV:-Tree}"
export VLLM_ENV="${VLLM_ENV:-vllm-cu128}"
# Keep FlashInfer sampling opt-in because wheel/driver combinations vary; this
# does not disable FP8 model execution or the automatically selected attention
# backend on Blackwell GPUs.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
#export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-}"
if [[ -n "${ATTENTION_BACKEND:-}" ]]; then
    export VLLM_ATTENTION_BACKEND="$ATTENTION_BACKEND"
else
    unset VLLM_ATTENTION_BACKEND
fi
export VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"

export EDITOR_GPUS="${EDITOR_GPUS:-0,1}"
export EDITOR_TP="${EDITOR_TP:-2}"
export EDITOR_MODEL_DIR="${EDITOR_MODEL_DIR:-$HOME/new_models/DeepSeek-R1-Distill-Qwen-32B-FP8}"
export EDITOR_REQUIRE_FP8="${EDITOR_REQUIRE_FP8:-1}"

export VERIFIER_GPUS="${VERIFIER_GPUS:-2}"
export VERIFIER_TP="${VERIFIER_TP:-1}"
export VERIFIER_MODEL_DIR="${VERIFIER_MODEL_DIR:-$HOME/models}"

export TARGET_GPUS="${TARGET_GPUS:-3}"
export TARGET_TP="${TARGET_TP:-1}"
export TARGET_MODEL_DIR="${TARGET_MODEL_DIR:-$HOME/models}"

export OUTPUT_DIR="${OUTPUT_DIR:-$HOME/Aevolve/artifacts/aevolve_full400_strict_fixedpool_qwen14b_seed42}"
export AEVOLVE_OPTIMIZER_API_KEY="${AEVOLVE_OPTIMIZER_API_KEY:-${DEEPSEEK_API_KEY:-}}"
export AEVOLVE_VERIFIER_API_KEY="${AEVOLVE_VERIFIER_API_KEY:-${DEEPSEEK_API_KEY:-$AEVOLVE_OPTIMIZER_API_KEY}}"
export USE_REMOTE_VERIFIER="${USE_REMOTE_VERIFIER:-0}"
export REMOTE_VERIFIER_API_BASE="${REMOTE_VERIFIER_API_BASE:-https://api.deepseek.com/v1}"
export REMOTE_VERIFIER_MODEL="${REMOTE_VERIFIER_MODEL:-deepseek-v4-flash}"
export REMOTE_VERIFIER_API_KEY="${REMOTE_VERIFIER_API_KEY:-$AEVOLVE_VERIFIER_API_KEY}"
export ANCHOR_ROOT="${ANCHOR_ROOT:-$HOME/Aevolve/data/anchors/math_l34_qwen14b_pilot_v1}"

# A REGENERATE run must never silently mix manifests, caches, or lineage files
# from an older experiment.  Check this before importing models or reserving GPUs.
if [[ "${AEVOLVE_PIPELINE_MODE:-legacy}" == "regenerate_v1" ]] && \
   [[ -e "$OUTPUT_DIR/run_manifest.json" || -e "$OUTPUT_DIR/final_result.json" || -e "$OUTPUT_DIR/lineages" ]]; then
  echo "REGENERATE output directory already contains a scientific run: $OUTPUT_DIR" >&2
  echo "Choose a new OUTPUT_DIR; existing results will not be overwritten." >&2
  exit 2
fi

: "${OPENEVOLVE_ENV:?set OPENEVOLVE_ENV to the OpenEvolve conda environment}"
: "${EVALTREE_ENV:?set EVALTREE_ENV to the EvalTree conda environment}"
: "${VLLM_ENV:?set VLLM_ENV to the vLLM conda environment}"
: "${AEVOLVE_OPTIMIZER_API_KEY:?set AEVOLVE_OPTIMIZER_API_KEY}"
: "${EDITOR_GPUS:?set EDITOR_GPUS, for example 0,1}"
: "${TARGET_GPUS:?set TARGET_GPUS, for example 3}"
: "${EDITOR_MODEL_DIR:?set EDITOR_MODEL_DIR to the DeepSeek-R1-Distill-Qwen-32B-FP8 directory}"
: "${TARGET_MODEL_DIR:?set TARGET_MODEL_DIR to the target Qwen-14B directory}"
if [[ "$USE_REMOTE_VERIFIER" == "1" ]]; then
  : "${REMOTE_VERIFIER_API_BASE:?set REMOTE_VERIFIER_API_BASE}"
  : "${REMOTE_VERIFIER_MODEL:?set REMOTE_VERIFIER_MODEL}"
  : "${REMOTE_VERIFIER_API_KEY:?set REMOTE_VERIFIER_API_KEY or DEEPSEEK_API_KEY}"
else
  : "${VERIFIER_GPUS:?set VERIFIER_GPUS, for example 2}"
  : "${VERIFIER_MODEL_DIR:?set VERIFIER_MODEL_DIR to the verifier Qwen-14B directory}"
fi

if [[ ! -d "$EDITOR_MODEL_DIR" ]]; then
  echo "DeepSeek-R1-Distill-Qwen-32B-FP8 editor directory does not exist: $EDITOR_MODEL_DIR" >&2
  echo "Set the actual path first, for example: export EDITOR_MODEL_DIR=/path/to/DeepSeek-R1-Distill-Qwen-32B-FP8" >&2
  exit 2
fi

if [[ "$USE_REMOTE_VERIFIER" != "1" && ! -d "$VERIFIER_MODEL_DIR" ]]; then
  echo "Qwen-14B verifier directory does not exist: $VERIFIER_MODEL_DIR" >&2
  exit 2
fi
if [[ ! -d "$TARGET_MODEL_DIR" ]]; then
  echo "Qwen-14B target directory does not exist: $TARGET_MODEL_DIR" >&2
  exit 2
fi

EDITOR_MODEL_TYPE="$(python - "$EDITOR_MODEL_DIR/config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    print(json.load(handle).get("model_type", ""))
PY
)"

# Fail before reserving GPUs if the vLLM environment cannot even resolve the
# checkpoint architecture. Qwen3.5-family checkpoints require a recent,
# mutually compatible vLLM + Transformers installation.
if ! conda run --no-capture-output -n "$VLLM_ENV" \
  python -c 'from transformers import AutoConfig; import sys; AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=True)' \
  "$EDITOR_MODEL_DIR"; then
  echo "The $VLLM_ENV environment cannot load editor model_type=$EDITOR_MODEL_TYPE." >&2
  echo "Upgrade vLLM and Transformers together in that environment, then rerun." >&2
  echo "Check with: conda run -n $VLLM_ENV python -c 'import vllm, transformers; print(vllm.__version__, transformers.__version__)'" >&2
  exit 2
fi

if ! CUDA_VISIBLE_DEVICES="$EDITOR_GPUS" \
  conda run --no-capture-output -n "$VLLM_ENV" \
  python - "$EDITOR_MODEL_DIR/config.json" "$EDITOR_REQUIRE_FP8" <<'PY'
import json
import sys
import torch

print(f"vLLM preflight: torch={torch.__version__} compiled_cuda={torch.version.cuda}")
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable to this PyTorch build; install the vLLM/Torch "
        "wheel matching the server driver's CUDA capability"
    )
capabilities = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
print(
    f"vLLM preflight: GPUs={torch.cuda.device_count()} "
    f"first={torch.cuda.get_device_name(0)} capabilities={capabilities}"
)
with open(sys.argv[1], encoding="utf-8") as handle:
    checkpoint = json.load(handle)
quantization = checkpoint.get("quantization_config") or {}
quant_method = str(quantization.get("quant_method", "")).lower()
is_fp8 = "fp8" in quant_method or "fp8" in str(quantization).lower()
if sys.argv[2] == "1" and not is_fp8:
    raise RuntimeError(
        "EDITOR_REQUIRE_FP8=1 but checkpoint config has no FP8 quantization metadata"
    )
if is_fp8 and any(capability < (7, 5) for capability in capabilities):
    raise RuntimeError(
        "FP8 checkpoint is incompatible with the selected GPU: vLLM FP8 "
        "weight-only execution requires compute capability >= 7.5"
    )
PY
then
  echo "The editor checkpoint, PyTorch CUDA runtime, or quantization is incompatible with the selected GPUs." >&2
  echo "Use a cu128 runtime and select GPUs compatible with the checkpoint quantization." >&2
  exit 2
fi

if ! conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -c 'import fastapi, peft, torch, transformers, uvicorn'; then
  echo "Gradient worker dependencies are missing from $OPENEVOLVE_ENV." >&2
  echo "Install them with: conda run -n $OPENEVOLVE_ENV pip install -r $HOME/Aevolve/requirements-v1.txt" >&2
  exit 2
fi

AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
EVALTREE_ROOT="${EVALTREE_ROOT:-$HOME/EvalTree}"
OPENEVOLVE_ROOT="${OPENEVOLVE_ROOT:-$AEVOLVE_ROOT/openevolve}"
OUTPUT_DIR="${OUTPUT_DIR:-$HOME/Aevolve/artifacts/aevolve_full400_strict_fixedpool_qwen14b_seed42}"
AEVOLVE_PACKAGE_PARENT="$(dirname "$AEVOLVE_ROOT")"

# Anchor support is checked before any editor/verifier/gradient model is loaded.
# The expensive MATH screening is a separate cached stage and is never repeated here.
if [[ "${AEVOLVE_PIPELINE_MODE:-legacy}" == "regenerate_v1" ]]; then
  if ! env PYTHONPATH="$AEVOLVE_PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
    python -m Aevolve.anchors --config "$AEVOLVE_ROOT/configs/anchors/math_l34_qwen14b.yaml" \
      preflight --anchor-root "$ANCHOR_ROOT" \
      --heldout-dataset "$EVALTREE_ROOT/Datasets/SyntheticMath400/dataset.jsonl"; then
    echo "Anchor preflight failed; no GPU service was started." >&2
    echo "Build it first with: $AEVOLVE_ROOT/run_anchor_pool_4gpu.sh" >&2
    exit 2
  fi
fi

# ``python -m Aevolve...`` requires the directory containing the Aevolve
# package, not the package directory itself, on sys.path.  Verify this before
# loading any model so a packaging mistake cannot waste a GPU startup cycle.
if ! env PYTHONPATH="$AEVOLVE_PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -c 'import Aevolve.run_regenerate_v1_pipeline, Aevolve.v1_gradient_worker'; then
  echo "Cannot import Aevolve modules from package parent: $AEVOLVE_PACKAGE_PARENT" >&2
  echo "Set AEVOLVE_ROOT to the directory containing Aevolve/__init__.py." >&2
  exit 2
fi

OPTIMIZER_API_BASE="${OPTIMIZER_API_BASE:-https://api.deepseek.com/v1}"
OPTIMIZER_MODEL="${OPTIMIZER_MODEL:-deepseek-v4-flash}"
EDITOR_SERVED_MODEL="${EDITOR_SERVED_MODEL:-DeepSeek-R1-Distill-Qwen-32B-FP8}"
VERIFIER_SERVED_MODEL="${VERIFIER_SERVED_MODEL:-Qwen3-14B-verifier}"
TARGET_SERVED_MODEL="${TARGET_SERVED_MODEL:-Qwen3-14B-target}"

if [[ "$USE_REMOTE_VERIFIER" == "1" ]]; then
  RESOLVED_VERIFIER_API_BASE="$REMOTE_VERIFIER_API_BASE"
  RESOLVED_VERIFIER_MODEL="$REMOTE_VERIFIER_MODEL"
  RESOLVED_VERIFIER_API_KEY="$REMOTE_VERIFIER_API_KEY"
  RESOLVED_VERIFIER_CHECKPOINT=""
else
  RESOLVED_VERIFIER_API_BASE="http://127.0.0.1:${VERIFIER_PORT:-8003}/v1"
  RESOLVED_VERIFIER_MODEL="$VERIFIER_SERVED_MODEL"
  RESOLVED_VERIFIER_API_KEY="dummy"
  RESOLVED_VERIFIER_CHECKPOINT="$VERIFIER_MODEL_DIR"
fi
export AEVOLVE_VERIFIER_API_KEY="$RESOLVED_VERIFIER_API_KEY"

EDITOR_PORT="${EDITOR_PORT:-8002}"
VERIFIER_PORT="${VERIFIER_PORT:-8003}"
TARGET_PORT="${TARGET_PORT:-8004}"
EDITOR_TP="${EDITOR_TP:-2}"
VERIFIER_TP="${VERIFIER_TP:-1}"
TARGET_TP="${TARGET_TP:-1}"
EDITOR_MAX_MODEL_LEN="${EDITOR_MAX_MODEL_LEN:-32768}"
VERIFIER_MAX_MODEL_LEN="${VERIFIER_MAX_MODEL_LEN:-32768}"
TARGET_MAX_MODEL_LEN="${TARGET_MAX_MODEL_LEN:-8192}"
TARGET_MAX_TOKENS="${TARGET_MAX_TOKENS:-6144}"
EDITOR_MAX_TOKENS="${EDITOR_MAX_TOKENS:-16384}"
VERIFIER_MAX_TOKENS="${VERIFIER_MAX_TOKENS:-16384}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.95}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-8}"
VLLM_START_TIMEOUT="${VLLM_START_TIMEOUT:-600}"

# Framework-validation profile: retain the complete KBU + LoRA-gradient path
# while keeping wall-clock time near 2--3 hours on the reference 4x5090 host.
ITERATIONS="${ITERATIONS:-3}"
NUM_ISLANDS="${NUM_ISLANDS:-2}"
MAX_SEEDS="${MAX_SEEDS:-4}"
EVAL_POOL_SIZE="${EVAL_POOL_SIZE:-50}"
BASELINE_ANCHOR_WORKERS="${BASELINE_ANCHOR_WORKERS:-8}"
VERIFIER_MAX_ATTEMPTS="${VERIFIER_MAX_ATTEMPTS:-3}"
KBU_SAMPLES="${KBU_SAMPLES:-4}"
KBU_CALIBRATION_SIZE="${KBU_CALIBRATION_SIZE:-8}"
GRADIENT_SUBSET_SIZE="${GRADIENT_SUBSET_SIZE:-4}"
TOP_K="${TOP_K:-3}"

mkdir -p "$OUTPUT_DIR/vllm_logs"

declare -a VLLM_PGIDS=()
declare -a VLLM_NAMES=()
CLEANUP_DONE=0

cleanup_vllm() {
  local exit_code=$?
  if [[ "$CLEANUP_DONE" == 1 ]]; then
    return "$exit_code"
  fi
  CLEANUP_DONE=1
  trap - EXIT

  local index pgid name
  for ((index=${#VLLM_PGIDS[@]}-1; index>=0; index--)); do
    pgid="${VLLM_PGIDS[$index]}"
    name="${VLLM_NAMES[$index]}"
    if kill -0 -- "-$pgid" 2>/dev/null; then
      echo "Stopping owned vLLM service: $name (process group $pgid)" >&2
      kill -TERM -- "-$pgid" 2>/dev/null || true
    fi
  done

  local deadline=$((SECONDS + 30))
  while (( SECONDS < deadline )); do
    local alive=0
    for pgid in "${VLLM_PGIDS[@]}"; do
      if kill -0 -- "-$pgid" 2>/dev/null; then
        alive=1
        break
      fi
    done
    (( alive == 0 )) && break
    sleep 1
  done

  for pgid in "${VLLM_PGIDS[@]}"; do
    if kill -0 -- "-$pgid" 2>/dev/null; then
      kill -KILL -- "-$pgid" 2>/dev/null || true
    fi
    wait "$pgid" 2>/dev/null || true
  done
  echo "Owned vLLM services stopped; GPU memory released." >&2
  return "$exit_code"
}
trap cleanup_vllm EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

assert_port_free() {
  local name=$1 port=$2
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
    echo "Refusing to start $name: port $port already serves an API." >&2
    echo "This launcher only shuts down processes that it starts itself." >&2
    exit 2
  fi
}

start_vllm() {
  local name=$1 gpus=$2 model_dir=$3 served_model=$4 port=$5 tp=$6 max_len=$7
  shift 7
  local log_path="$OUTPUT_DIR/vllm_logs/$name.log"
  assert_port_free "$name" "$port"
  echo "Starting $name on GPU(s) $gpus, port $port; log: $log_path" >&2
  setsid env CUDA_VISIBLE_DEVICES="$gpus" \
    conda run --no-capture-output -n "$VLLM_ENV" \
    python -m vllm.entrypoints.openai.api_server \
      --model "$model_dir" \
      --served-model-name "$served_model" \
      --port "$port" \
      --tensor-parallel-size "$tp" \
      --max-model-len "$max_len" \
      --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
      --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
      "$@" \
      >"$log_path" 2>&1 &
  local pgid=$!
  VLLM_PGIDS+=("$pgid")
  VLLM_NAMES+=("$name")
}

start_gradient_worker() {
  local name=$1 gpus=$2 model_dir=$3 served_model=$4 port=$5 max_model_len=$6
  local log_path="$OUTPUT_DIR/vllm_logs/$name.log"
  assert_port_free "$name" "$port"
  echo "Starting $name on GPU(s) $gpus, port $port; log: $log_path" >&2
  setsid env CUDA_VISIBLE_DEVICES="$gpus" \
    PYTHONPATH="$AEVOLVE_PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
    python -m Aevolve.v1_gradient_worker --model "$model_dir" \
      --served-model-name "$served_model" --port "$port" \
      --max-model-len "$max_model_len" \
      >"$log_path" 2>&1 &
  local pgid=$!
  VLLM_PGIDS+=("$pgid")
  VLLM_NAMES+=("$name")
}

wait_for_vllm() {
  local name=$1 port=$2 pgid=$3 log_path="$OUTPUT_DIR/vllm_logs/$1.log"
  local deadline=$((SECONDS + VLLM_START_TIMEOUT))
  while (( SECONDS < deadline )); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
      echo "$name is ready on port $port" >&2
      return 0
    fi
    if ! kill -0 "$pgid" 2>/dev/null; then
      echo "$name exited before becoming ready. Error summary and last 200 log lines:" >&2
      grep -nE -B 4 -A 12 \
        'ERROR|CRITICAL|Traceback|RuntimeError|ValueError|AssertionError|CUDA|NCCL|out of memory|No available kernel|EngineCore' \
        "$log_path" | tail -n 160 >&2 || true
      tail -n 200 "$log_path" >&2 || true
      return 1
    fi
    sleep 2
  done
  echo "$name did not become ready within ${VLLM_START_TIMEOUT}s. Last 200 log lines:" >&2
  tail -n 200 "$log_path" >&2 || true
  return 1
}

PORTABLE_VLLM_ARGS=()
if [[ "$VLLM_ENFORCE_EAGER" == "1" ]]; then
  PORTABLE_VLLM_ARGS+=(--enforce-eager)
fi
EDITOR_VLLM_ARGS=("${PORTABLE_VLLM_ARGS[@]}")
if [[ "$EDITOR_MODEL_TYPE" == "qwen3_5" ]]; then
  EDITOR_VLLM_ARGS+=(--language-model-only)
fi
start_vllm editor "$EDITOR_GPUS" "$EDITOR_MODEL_DIR" "$EDITOR_SERVED_MODEL" \
  "$EDITOR_PORT" "$EDITOR_TP" "$EDITOR_MAX_MODEL_LEN" "${EDITOR_VLLM_ARGS[@]}"
editor_pgid=${VLLM_PGIDS[-1]}
if [[ "$USE_REMOTE_VERIFIER" == "1" ]]; then
  echo "Using remote verifier: $RESOLVED_VERIFIER_MODEL at $RESOLVED_VERIFIER_API_BASE" >&2
else
  start_vllm verifier "$VERIFIER_GPUS" "$VERIFIER_MODEL_DIR" "$VERIFIER_SERVED_MODEL" \
    "$VERIFIER_PORT" "$VERIFIER_TP" "$VERIFIER_MAX_MODEL_LEN" "${PORTABLE_VLLM_ARGS[@]}"
  verifier_pgid=${VLLM_PGIDS[-1]}
fi
start_gradient_worker target_gradient "$TARGET_GPUS" "$TARGET_MODEL_DIR" \
  "$TARGET_SERVED_MODEL" "$TARGET_PORT" "$TARGET_MAX_MODEL_LEN"
target_pgid=${VLLM_PGIDS[-1]}

wait_for_vllm editor "$EDITOR_PORT" "$editor_pgid"
if [[ "$USE_REMOTE_VERIFIER" != "1" ]]; then
  wait_for_vllm verifier "$VERIFIER_PORT" "$verifier_pgid"
fi
wait_for_vllm target_gradient "$TARGET_PORT" "$target_pgid"

echo "All owned vLLM services are ready; starting Aevolve." >&2
if [[ "${RECOVER_ONLY:-0}" == "1" ]]; then
  echo "Recovering KBU/gradient scores from existing Stage3 generations." >&2
  env PYTHONPATH="$AEVOLVE_PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
    python -m Aevolve.recover_v1_surrogates \
      --output-dir "$OUTPUT_DIR" \
      --evaltree-root "$EVALTREE_ROOT" \
      --verifier-api-base "$RESOLVED_VERIFIER_API_BASE" \
      --verifier-model "$RESOLVED_VERIFIER_MODEL" \
      --target-api-base "http://127.0.0.1:$TARGET_PORT/v1" \
      --target-model "$TARGET_SERVED_MODEL" \
      --gradient-api-base "http://127.0.0.1:$TARGET_PORT/v1" \
      --kbu-samples "$KBU_SAMPLES" \
      --gradient-subset-size "$GRADIENT_SUBSET_SIZE" \
      --top-k "$TOP_K"
  exit $?
fi
if [[ "${AEVOLVE_PIPELINE_MODE:-legacy}" == "regenerate_v1" ]]; then
  env PYTHONPATH="$AEVOLVE_PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
    python -m Aevolve.run_regenerate_v1_pipeline \
      --evaltree-root "$EVALTREE_ROOT" \
      --openevolve-root "$OPENEVOLVE_ROOT" \
      --anchor-root "$ANCHOR_ROOT" \
      --evaluation-bundles-per-program "${EVALUATION_BUNDLES_PER_PROGRAM:-2}" \
      --optimizer-api-base "$OPTIMIZER_API_BASE" \
      --optimizer-model "$OPTIMIZER_MODEL" \
      --editor-api-base "http://127.0.0.1:$EDITOR_PORT/v1" \
      --editor-model "$EDITOR_SERVED_MODEL" \
      --editor-checkpoint "$EDITOR_MODEL_DIR" \
      --verifier-api-base "$RESOLVED_VERIFIER_API_BASE" \
      --verifier-model "$RESOLVED_VERIFIER_MODEL" \
      --verifier-checkpoint "$RESOLVED_VERIFIER_CHECKPOINT" \
      --target-api-base "http://127.0.0.1:$TARGET_PORT/v1" \
      --target-model "$TARGET_SERVED_MODEL" \
      --target-checkpoint "$TARGET_MODEL_DIR" \
      --target-max-tokens "$TARGET_MAX_TOKENS" \
      --editor-max-tokens "$EDITOR_MAX_TOKENS" \
      --verifier-max-tokens "$VERIFIER_MAX_TOKENS" \
      --gradient-api-base "http://127.0.0.1:$TARGET_PORT/v1" \
      --iterations "$ITERATIONS" \
      --num-islands "$NUM_ISLANDS" \
      --max-lineages "${MAX_LINEAGES:-4}" \
      --seed-count "$MAX_SEEDS" \
      --attempted-candidates "${ATTEMPTED_CANDIDATES:-16}" \
      --kbu-samples "$KBU_SAMPLES" \
      --min-boundary-count "${MIN_BOUNDARY_COUNT:-4}" \
      --gradient-subset-size "$GRADIENT_SUBSET_SIZE" \
      --bootstrap-samples "${BOOTSTRAP_SAMPLES:-200}" \
      --invalid-patch-retries "${INVALID_PATCH_RETRIES:-2}" \
      --editor-attempts-per-source "${EDITOR_ATTEMPTS_PER_SOURCE:-2}" \
      --editor-workers "${EDITOR_WORKERS:-4}" \
      --target-workers "${TARGET_WORKERS:-4}" \
      --seed 42 \
      --output-dir "$OUTPUT_DIR" \
      "$@"
  exit $?
fi
env PYTHONPATH="$AEVOLVE_PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -m Aevolve.run_v1_pipeline \
    --evaltree-root "$EVALTREE_ROOT" \
    --evaltree-conda-env "$EVALTREE_ENV" \
    --openevolve-root "$OPENEVOLVE_ROOT" \
    --optimizer-api-base "$OPTIMIZER_API_BASE" \
    --optimizer-model "$OPTIMIZER_MODEL" \
    --editor-api-base "http://127.0.0.1:$EDITOR_PORT/v1" \
    --editor-model "$EDITOR_SERVED_MODEL" \
    --verifier-api-base "$RESOLVED_VERIFIER_API_BASE" \
    --verifier-model "$RESOLVED_VERIFIER_MODEL" \
    --target-api-base "http://127.0.0.1:$TARGET_PORT/v1" \
    --target-model "$TARGET_SERVED_MODEL" \
    --baseline-target-api-base "${BASELINE_TARGET_API_BASE:-http://127.0.0.1:$VERIFIER_PORT/v1}" \
    --baseline-target-model "${BASELINE_TARGET_MODEL:-$VERIFIER_SERVED_MODEL}" \
    --baseline-anchor-workers "$BASELINE_ANCHOR_WORKERS" \
    --gradient-api-base "http://127.0.0.1:$TARGET_PORT/v1" \
    --iterations "$ITERATIONS" \
    --num-islands "$NUM_ISLANDS" \
    --max-seeds "$MAX_SEEDS" \
    --eval-pool-size "$EVAL_POOL_SIZE" \
    --verifier-max-attempts "$VERIFIER_MAX_ATTEMPTS" \
    --kbu-samples "$KBU_SAMPLES" \
    --kbu-calibration-size "$KBU_CALIBRATION_SIZE" \
    --gradient-subset-size "$GRADIENT_SUBSET_SIZE" \
    --score-mode geometric \
    --eval-pool-seed 42 \
    --top-k "$TOP_K" \
    --finetune-eval-size 64 \
    --finetune-eval-seed 1042 \
    --output-dir "$OUTPUT_DIR" \
    "$@"

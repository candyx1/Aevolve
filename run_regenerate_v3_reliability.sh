#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

# AnchorPool V3 Phase-A pilot:
#   1 lineage x 3 explicit dependency hypotheses x 16 fixed slots = 48 slots.
# It starts only the local editor.  DeepSeek-V4-Flash supplies the remote
# structural verifier and two blind gold solves; target/KBU/gradient stay off.

export AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export EVALTREE_ROOT="${EVALTREE_ROOT:-$HOME/EvalTree}"
export OPENEVOLVE_ENV="${OPENEVOLVE_ENV:-ai4ai}"
export VLLM_ENV="${VLLM_ENV:-vllm-cu128}"
export EDITOR_GPUS="${EDITOR_GPUS:-0,1}"
export EDITOR_TP="${EDITOR_TP:-2}"
export EDITOR_MODEL_DIR="${EDITOR_MODEL_DIR:-$HOME/new_models/DeepSeek-R1-Distill-Qwen-32B-FP8}"
export EDITOR_SERVED_MODEL="${EDITOR_SERVED_MODEL:-DeepSeek-R1-Distill-Qwen-32B-FP8}"
export EDITOR_PORT="${EDITOR_PORT:-8002}"
export EDITOR_MAX_MODEL_LEN="${EDITOR_MAX_MODEL_LEN:-32768}"
export EDITOR_MAX_TOKENS="${EDITOR_MAX_TOKENS:-16384}"
export EDITOR_WORKERS="${EDITOR_WORKERS:-4}"
export VERIFIER_WORKERS="${VERIFIER_WORKERS:-4}"
export GOLD_WORKERS="${GOLD_WORKERS:-4}"
export GOLD_MAX_TOKENS="${GOLD_MAX_TOKENS:-16384}"
export ANCHOR_ROOT="${ANCHOR_ROOT:-$HOME/Aevolve/data/anchors/math_l34_qwen14b_pilot_v1}"
export OUTPUT_DIR="${OUTPUT_DIR:-$HOME/Aevolve/artifacts/regenerate_anchorpool_v3_reliability_r4_seed42}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.95}"
export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-8}"
export VLLM_START_TIMEOUT="${VLLM_START_TIMEOUT:-600}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

: "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY without placing it on the command line}"
: "${ALLOW_PAID_API:?set ALLOW_PAID_API=1 after reviewing the 96-logical-call pilot budget}"
if [[ "$ALLOW_PAID_API" != "1" ]]; then
  echo "Refusing paid V3 requests: ALLOW_PAID_API must equal 1." >&2
  exit 2
fi
if [[ ! -d "$EDITOR_MODEL_DIR" ]]; then
  echo "Editor checkpoint does not exist: $EDITOR_MODEL_DIR" >&2
  exit 2
fi

PACKAGE_PARENT="$(dirname "$AEVOLVE_ROOT")"
export AEVOLVE_VERIFIER_API_KEY="${AEVOLVE_VERIFIER_API_KEY:-$DEEPSEEK_API_KEY}"

# Anchor support and Python imports are checked before GPU reservation.
env PYTHONPATH="$PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -m Aevolve.anchors \
    --config "$AEVOLVE_ROOT/configs/anchors/math_l34_qwen14b.yaml" \
    preflight \
    --anchor-root "$ANCHOR_ROOT" \
    --heldout-dataset "$EVALTREE_ROOT/Datasets/SyntheticMath400/dataset.jsonl"

env PYTHONPATH="$PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -c 'import httpx, pydantic; import Aevolve.run_regenerate_v3_reliability, Aevolve.v3_gold.client'

conda run --no-capture-output -n "$VLLM_ENV" \
  python -c 'from transformers import AutoConfig; import sys; AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=True)' \
  "$EDITOR_MODEL_DIR"

mkdir -p "$OUTPUT_DIR/vllm_logs"
editor_log="$OUTPUT_DIR/vllm_logs/editor.log"
editor_pgid=""

cleanup() {
  local status=$?
  trap - EXIT
  if [[ -n "$editor_pgid" ]] && kill -0 -- "-$editor_pgid" 2>/dev/null; then
    echo "Stopping owned editor service (process group $editor_pgid)." >&2
    kill -TERM -- "-$editor_pgid" 2>/dev/null || true
    local deadline=$((SECONDS + 30))
    while (( SECONDS < deadline )) && kill -0 -- "-$editor_pgid" 2>/dev/null; do
      sleep 1
    done
    if kill -0 -- "-$editor_pgid" 2>/dev/null; then
      kill -KILL -- "-$editor_pgid" 2>/dev/null || true
    fi
  fi
  return "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if curl -fsS --max-time 2 "http://127.0.0.1:$EDITOR_PORT/v1/models" >/dev/null 2>&1; then
  echo "Port $EDITOR_PORT already serves an API; refusing to own/stop an unknown process." >&2
  exit 2
fi

editor_args=()
if [[ "$(python - "$EDITOR_MODEL_DIR/config.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding='utf-8')).get('model_type', ''))
PY
)" == "qwen3_5" ]]; then
  editor_args+=(--language-model-only)
fi

echo "Starting V3 editor on GPU(s) $EDITOR_GPUS; log: $editor_log" >&2
setsid env CUDA_VISIBLE_DEVICES="$EDITOR_GPUS" \
  conda run --no-capture-output -n "$VLLM_ENV" \
  python -m vllm.entrypoints.openai.api_server \
    --model "$EDITOR_MODEL_DIR" \
    --served-model-name "$EDITOR_SERVED_MODEL" \
    --port "$EDITOR_PORT" \
    --tensor-parallel-size "$EDITOR_TP" \
    --max-model-len "$EDITOR_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
    "${editor_args[@]}" \
    >"$editor_log" 2>&1 &
editor_pgid=$!

deadline=$((SECONDS + VLLM_START_TIMEOUT))
while (( SECONDS < deadline )); do
  if curl -fsS --max-time 3 "http://127.0.0.1:$EDITOR_PORT/v1/models" >/dev/null 2>&1; then
    echo "V3 editor is ready; starting fixed reliability pilot." >&2
    break
  fi
  if ! kill -0 "$editor_pgid" 2>/dev/null; then
    echo "Editor exited before becoming ready. Last 200 lines:" >&2
    tail -n 200 "$editor_log" >&2 || true
    exit 1
  fi
  sleep 2
done
if ! curl -fsS --max-time 3 "http://127.0.0.1:$EDITOR_PORT/v1/models" >/dev/null 2>&1; then
  echo "Editor did not become ready within ${VLLM_START_TIMEOUT}s." >&2
  tail -n 200 "$editor_log" >&2 || true
  exit 1
fi

resume_args=()
if [[ "${RESUME:-0}" == "1" ]]; then
  resume_args+=(--resume)
fi

env PYTHONPATH="$PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -m Aevolve.run_regenerate_v3_reliability \
    --evaltree-root "$EVALTREE_ROOT" \
    --anchor-root "$ANCHOR_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --lineage-id "${LINEAGE_ID:-COMB_ENUM+PROBABILITY}" \
    --evaluation-bundles-per-program "${EVALUATION_BUNDLES_PER_PROGRAM:-2}" \
    --slots-per-hypothesis "${SLOTS_PER_HYPOTHESIS:-16}" \
    --editor-api-base "http://127.0.0.1:$EDITOR_PORT/v1" \
    --editor-model "$EDITOR_SERVED_MODEL" \
    --editor-max-tokens "$EDITOR_MAX_TOKENS" \
    --editor-workers "$EDITOR_WORKERS" \
    --verifier-api-base "${VERIFIER_API_BASE:-https://api.deepseek.com/v1}" \
    --verifier-model "${VERIFIER_MODEL:-deepseek-v4-flash}" \
    --verifier-max-tokens "${VERIFIER_MAX_TOKENS:-16384}" \
    --verifier-workers "$VERIFIER_WORKERS" \
    --gold-api-base "${GOLD_API_BASE:-https://api.deepseek.com/v1}" \
    --gold-model "${GOLD_MODEL:-deepseek-v4-flash}" \
    --gold-effort "${GOLD_EFFORT:-high}" \
    --gold-max-tokens "$GOLD_MAX_TOKENS" \
    --gold-workers "$GOLD_WORKERS" \
    --max-http-attempts "${MAX_HTTP_ATTEMPTS:-288}" \
    --provider-epoch "${PROVIDER_EPOCH:-2026-09-05-flash0731-observed-not-pinned}" \
    --seed "${SEED:-42}" \
    --allow-paid-api \
    "${resume_args[@]}" \
    "$@"

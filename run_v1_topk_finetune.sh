#!/usr/bin/env bash
set -Eeuo pipefail

# Run after run_v1_with_vllm.sh has finished and released its vLLM processes.
: "${OPENEVOLVE_ENV:=ai4ai}"
: "${FINETUNE_ENV:=Tree}"
: "${VLLM_ENV:=vllm-cu128}"
: "${AEVOLVE_ROOT:=$HOME/Aevolve}"
: "${SEARCH_OUTPUT:=$HOME/artifacts/aevolve_v1_difficulty_topk}"
: "${TARGET_MODEL_DIR:=$HOME/new_models/Qwen2.5-7B-Instruct}"
: "${VERIFIER_MODEL_DIR:=$HOME/models}"
: "${VERIFIER_SERVED_MODEL:=qwen-verifier}"
: "${VERIFIER_GPUS:=2,3}"
: "${VERIFIER_TP:=2}"
: "${FINETUNE_GPUS:=0}"
: "${TOP_K:=3}"
: "${VERIFIER_PORT:=8003}"
: "${VERIFIER_MAX_MODEL_LEN:=8192}"
: "${VLLM_GPU_MEMORY_UTILIZATION:=0.90}"

VERIFIER_LOG="$SEARCH_OUTPUT/top_k_verifier.log"
mkdir -p "$SEARCH_OUTPUT"

if curl -fsS --max-time 2 "http://127.0.0.1:$VERIFIER_PORT/v1/models" >/dev/null 2>&1; then
  echo "Port $VERIFIER_PORT is already occupied; refusing to manage an unowned server." >&2
  exit 2
fi

cleanup() {
  local code=$?
  trap - EXIT
  if [[ -n "${VERIFIER_PGID:-}" ]] && kill -0 -- "-$VERIFIER_PGID" 2>/dev/null; then
    kill -TERM -- "-$VERIFIER_PGID" 2>/dev/null || true
    for _ in {1..30}; do
      kill -0 -- "-$VERIFIER_PGID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$VERIFIER_PGID" 2>/dev/null || true
    wait "$VERIFIER_PGID" 2>/dev/null || true
  fi
  return "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

setsid env CUDA_VISIBLE_DEVICES="$VERIFIER_GPUS" \
  conda run --no-capture-output -n "$VLLM_ENV" \
  python -m vllm.entrypoints.openai.api_server \
    --model "$VERIFIER_MODEL_DIR" \
    --served-model-name "$VERIFIER_SERVED_MODEL" \
    --port "$VERIFIER_PORT" \
    --tensor-parallel-size "$VERIFIER_TP" \
    --max-model-len "$VERIFIER_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    >"$VERIFIER_LOG" 2>&1 &
VERIFIER_PGID=$!

deadline=$((SECONDS + 600))
until curl -fsS --max-time 3 "http://127.0.0.1:$VERIFIER_PORT/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "$VERIFIER_PGID" 2>/dev/null; then
    tail -n 50 "$VERIFIER_LOG" >&2 || true
    exit 1
  fi
  (( SECONDS < deadline )) || { tail -n 50 "$VERIFIER_LOG" >&2 || true; exit 1; }
  sleep 2
done

cd "$HOME"
env CUDA_VISIBLE_DEVICES="$FINETUNE_GPUS" \
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -m Aevolve.run_v1_topk_finetune \
    --search-output "$SEARCH_OUTPUT" \
    --top-k "$TOP_K" \
    --base-model "$TARGET_MODEL_DIR" \
    --finetune-conda-env "$FINETUNE_ENV" \
    --evaluation-conda-env "$FINETUNE_ENV" \
    --verifier-api-base "http://127.0.0.1:$VERIFIER_PORT/v1" \
    --verifier-model "$VERIFIER_SERVED_MODEL" \
    "$@"

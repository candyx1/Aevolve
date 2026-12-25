#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
GRADIENT_ENV="${GRADIENT_ENV:-ai4ai}"
TARGET_MODEL_DIR="${TARGET_MODEL_DIR:-$HOME/new_models/Meta-Llama-3.1-8B-Instruct}"
GRADIENT_GPUS="${GRADIENT_GPUS:-0,1}"
GRADIENT_PORT="${GRADIENT_PORT:-8010}"
R62_SOURCE="${R62_SOURCE:-$AEVOLVE_ROOT/artifacts/r62_llama_two_rounds}"
R62_OUTPUT="${R62_OUTPUT:-$AEVOLVE_ROOT/artifacts/r62_static_kbu_gradient}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
STATIC_STAGE="${STATIC_STAGE:-all}"
case "$STATIC_STAGE" in all|test) ;; *) echo 'STATIC_STAGE must be all or test'; exit 2 ;; esac
mkdir -p "$R62_OUTPUT/logs"
run_test() {
  conda run --no-capture-output -n "$GRADIENT_ENV" python -m Aevolve.v3_gold.r62_static_test \
    --source "$R62_SOURCE" --split "$R62_OUTPUT/probe12_test4.json" --model "$TARGET_MODEL_DIR" \
    --output "$R62_OUTPUT/test"
}
if [[ "$STATIC_STAGE" = test ]]; then
  [[ -f "$R62_OUTPUT/probe12_test4.json" ]] || { echo 'Missing saved probe12_test4.json; run full preflight first'; exit 1; }
  echo 'Test-only resume: preserving existing split and completed gradient results.'
  run_test
  exit 0
fi
PROBE_DATASET="${PROBE_DATASET:-$HOME/EvalTree/Datasets/SyntheticMath400/dataset.jsonl}"
conda run --no-capture-output -n "$GRADIENT_ENV" python -m Aevolve.v3_gold.r62_probe12 \
  --dataset "$PROBE_DATASET" --output "$R62_OUTPUT/probe12_test4.json"
args=(--source "$R62_SOURCE" --output "$R62_OUTPUT" --model "$TARGET_MODEL_DIR" --api-base "http://127.0.0.1:$GRADIENT_PORT/v1")
args+=(--probe-file "$R62_OUTPUT/probe12_test4.json")
[[ -z "${PROBE_CONTEXT:-}" ]] || args+=(--context "$PROBE_CONTEXT")
[[ -z "${PROBE_DATASET:-}" ]] || args+=(--dataset "$PROBE_DATASET")
conda run --no-capture-output -n "$GRADIENT_ENV" python -m Aevolve.v3_gold.r62_static_utility "${args[@]}" --audit
[[ "${AUDIT_ONLY:-0}" != 1 ]] || exit 0
# Refuse an occupied port; readiness must refer to our own worker.
conda run -n "$GRADIENT_ENV" python -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",int(sys.argv[1]))); s.close()' "$GRADIENT_PORT"
setsid env CUDA_VISIBLE_DEVICES="$GRADIENT_GPUS" conda run --no-capture-output -n "$GRADIENT_ENV" \
  python -m Aevolve.v1_gradient_worker --model "$TARGET_MODEL_DIR" \
  --served-model-name llama-static-gradient --port "$GRADIENT_PORT" \
  --max-length "${GRADIENT_MAX_LENGTH:-8192}" --max-model-len 16384 \
  --lora-rank "${LORA_RANK:-64}" --lora-alpha "${LORA_ALPHA:-128}" \
  --lora-dropout 0 --target-modules q_proj,k_proj,v_proj,o_proj --seed 42 --strict-gradient \
  >"$R62_OUTPUT/logs/gradient.log" 2>&1 &
worker_pid=$!
cleanup() {
  kill -TERM -- "-$worker_pid" 2>/dev/null || true
  for _ in $(seq 1 30); do
    kill -0 -- "-$worker_pid" 2>/dev/null || break
    sleep 1
  done
  kill -KILL -- "-$worker_pid" 2>/dev/null || true
  wait "$worker_pid" 2>/dev/null || true
}
trap cleanup EXIT
echo "Starting HF gradient worker on GPU(s) $GRADIENT_GPUS; log: $R62_OUTPUT/logs/gradient.log"
ready=0
for _ in $(seq 1 450); do
  if ! kill -0 "$worker_pid" 2>/dev/null; then tail -n 80 "$R62_OUTPUT/logs/gradient.log"; exit 1; fi
  if curl --silent --fail "http://127.0.0.1:$GRADIENT_PORT/v1/utility-config" >/dev/null; then ready=1; break; fi
  sleep 2
done
[[ "$ready" = 1 ]] || { echo 'Gradient worker startup timeout'; exit 1; }
conda run --no-capture-output -n "$GRADIENT_ENV" python -m Aevolve.v3_gold.r62_static_utility "${args[@]}"
cleanup
trap - EXIT
if [[ "${RUN_TEST:-1}" = 1 ]]; then
  echo 'Gradient worker stopped; starting four single-GPU vLLM test replicas on GPUs 0,1,2,3.'
  run_test
fi

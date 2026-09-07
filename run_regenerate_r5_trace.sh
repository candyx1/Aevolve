#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
EVALTREE_ROOT="${EVALTREE_ROOT:-$HOME/EvalTree}"
OPENEVOLVE_ENV="${OPENEVOLVE_ENV:-ai4ai}"
R5_BUDGET_SECONDS="${R5_BUDGET_SECONDS:-7200}"
if [[ "${R5_BOUNDED:-0}" != "1" && "${DRY_RUN:-0}" != "1" ]]; then
  exec timeout --signal=TERM --kill-after=30s "${R5_BUDGET_SECONDS}s" \
    env R5_BOUNDED=1 bash "$0" "$@"
fi
start=$SECONDS
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
backend="${R5_NLL_BACKEND:-vllm}"
output="${R5_OUTPUT:-$AEVOLVE_ROOT/artifacts/v3_r5_difficulty_trace_${backend}_seed42}"
source_root="$AEVOLVE_ROOT/artifacts/regenerate_anchorpool_v3_reliability_r2_seed42"
common=(--parent "${R5_PARENT:-$AEVOLVE_ROOT/artifacts/v3_r4_kbu_gradient_dual_vllm_seed42}"
  --source-manifest "$source_root/run_manifest.json"
  --train "${R5_TRAIN:-$AEVOLVE_ROOT/data/anchors/math_l34_qwen14b_pilot_v1/processed/math_train_ingested.jsonl}"
  --exclude-dataset "$EVALTREE_ROOT/Datasets/SyntheticMath400/dataset.jsonl"
  --seeds "$source_root/lineages/COMB_ENUM+PROBABILITY/seeds"
  --output "$output" --nll-cache "${R5_NLL_CACHE:-$AEVOLVE_ROOT/artifacts/r5_raw_nll_cache}"
  --calibration-count "${R5_CALIBRATION_COUNT:-200}" --nll-backend "$backend")
if [[ "${RESUME:-0}" == "1" ]]; then common+=(--resume); fi
conda run --no-capture-output -n "$OPENEVOLVE_ENV" python -m Aevolve.v3_gold.r5_smoke \
  "${common[@]}" --stage prepare --dry-run
if [[ "${DRY_RUN:-0}" == "1" ]]; then exit 0; fi
# Up to one hour for fixed Solver A calibration requests. No target rollout regeneration.
conda run --no-capture-output -n "$OPENEVOLVE_ENV" python -m Aevolve.v3_gold.r5_smoke \
  "${common[@]}" --stage prepare --seconds "${R5_TEACHER_SECONDS:-3600}"
if [[ "$backend" == "vllm" ]]; then
  remaining=$((R5_BUDGET_SECONDS - (SECONDS-start) - 90))
  if ((remaining <= 0)); then echo "Budget exhausted before NLL." >&2; exit 124; fi
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" python -m Aevolve.v3_gold.r5_vllm_pool \
    --parent "${R5_PARENT:-$AEVOLVE_ROOT/artifacts/v3_r4_kbu_gradient_dual_vllm_seed42}" \
    --output "$output" --cache "${R5_NLL_CACHE:-$AEVOLVE_ROOT/artifacts/r5_raw_nll_cache}" \
    --model "${TARGET_MODEL_DIR:-$HOME/models}" --gpus "${R5_NLL_GPUS:-0,1,2,3}" \
    --vllm-env "${VLLM_ENV:-vllm-cu128}" --batch-size "${R5_NLL_BATCH_SIZE:-8}" --seconds "$remaining"
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" python -m Aevolve.v3_gold.r5_smoke \
    "${common[@]}" --stage measure --seconds 60
  exit 0
fi
port="${TARGET_PORT:-8004}"
model="${TARGET_MODEL_DIR:-$HOME/models}"
if curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
  echo "Port $port occupied; refusing to attach to an unrelated worker." >&2; exit 2
fi
mkdir -p "$output/logs"
worker_pgid=""
cleanup() {
  if [[ -n "$worker_pgid" ]]; then
    kill -TERM -- "-$worker_pgid" 2>/dev/null || true
    for ((i=0;i<15;i++)); do
      if ! kill -0 -- "-$worker_pgid" 2>/dev/null; then break; fi
      sleep 1
    done
    kill -KILL -- "-$worker_pgid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "R5 forward-only worker on GPU ${TARGET_GPUS:-0}; log: $output/logs/nll_worker.log"
setsid env CUDA_VISIBLE_DEVICES="${TARGET_GPUS:-0}" \
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" python -m Aevolve.v1_gradient_worker \
    --model "$model" --port "$port" --max-length 4096 --max-model-len 16384 \
    --seed 42 --strict-gradient >"$output/logs/nll_worker.log" 2>&1 &
worker_pgid=$!
deadline=$((SECONDS + 900))
while ! curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/utility-config" >/dev/null 2>&1; do
  if ! kill -0 "$worker_pgid" 2>/dev/null || ((SECONDS >= deadline)); then
    tail -n 50 "$output/logs/nll_worker.log" >&2; exit 1
  fi
  sleep 2
done
remaining=$((R5_BUDGET_SECONDS - (SECONDS-start) - 90))
if ((remaining <= 0)); then echo "Budget exhausted; resume with the same command." >&2; exit 124; fi
conda run --no-capture-output -n "$OPENEVOLVE_ENV" python -m Aevolve.v3_gold.r5_smoke \
  "${common[@]}" --stage measure --api-base "http://127.0.0.1:$port/v1" --seconds "$remaining"

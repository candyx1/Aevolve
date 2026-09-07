#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
output="${DIAGNOSTIC_OUTPUT:-$AEVOLVE_ROOT/artifacts/r5_token_diagnostic}"
common=(--parent "${R5_PARENT:-$AEVOLVE_ROOT/artifacts/v3_r5_difficulty_trace_vllm_seed42}"
  --r4-parent "$AEVOLVE_ROOT/artifacts/v3_r4_kbu_gradient_dual_vllm_seed42"
  --output "$output" --model "${TARGET_MODEL_DIR:-$HOME/models}")
conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" \
  python -m Aevolve.v3_gold.r5_diagnose "${common[@]}" --stage prepare
if [[ "${DRY_RUN:-0}" == "1" ]]; then exit 0; fi
mkdir -p "$output/logs"
echo "Token NLL diagnostic on GPU ${DIAGNOSTIC_GPU:-0}; batch=1, no teacher API calls."
env CUDA_VISIBLE_DEVICES="${DIAGNOSTIC_GPU:-0}" VLLM_WORKER_MULTIPROC_METHOD=spawn \
  timeout --signal=TERM --kill-after=30s "${DIAGNOSTIC_SECONDS:-1800}s" \
  conda run --no-capture-output -n "${VLLM_ENV:-vllm-cu128}" \
  python -m Aevolve.v3_gold.vllm_nll_worker --job "$output/token_job.json" \
  >"$output/logs/token_worker.log" 2>&1
conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" \
  python -m Aevolve.v3_gold.r5_diagnose "${common[@]}" --stage report

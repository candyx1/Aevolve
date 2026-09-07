#!/usr/bin/env bash
set -Eeuo pipefail
export AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export UTILITY_OUTPUT="${UTILITY_OUTPUT:-$AEVOLVE_ROOT/artifacts/v3_r4_kbu_gradient_dual_vllm_seed42}"
export KBU_RESULTS="$UTILITY_OUTPUT/kbu_results.json"
export TARGET_MODEL_DIR="${TARGET_MODEL_DIR:-$HOME/models}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
# Freeze inputs without starting the HF worker.
DRY_RUN=1 bash "$AEVOLVE_ROOT/run_regenerate_v4_utility.sh"
if [[ "${DRY_RUN:-0}" == "1" ]]; then exit 0; fi
conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" \
  python -m Aevolve.v3_gold.parallel_kbu --output "$UTILITY_OUTPUT" \
    --model "$TARGET_MODEL_DIR" --vllm-env "${VLLM_ENV:-vllm-cu128}" \
    --gpu-groups "${KBU_GPU_GROUPS:-0,1;2,3}" --ports "${KBU_PORTS:-8005,8006}" \
    --concurrency "${KBU_CONCURRENCY_PER_SERVER:-4}" \
    --max-model-len "${TARGET_MAX_MODEL_LEN:-16384}" \
    --memory-utilization "${KBU_GPU_MEMORY_UTILIZATION:-0.9}" \
    --startup-timeout "${WORKER_START_TIMEOUT:-900}"
# The sampler releases both vLLM process groups before HF allocates its model.
RESUME=1 bash "$AEVOLVE_ROOT/run_regenerate_v4_utility.sh"

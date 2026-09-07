#!/usr/bin/env bash
set -Eeuo pipefail
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" python -m Aevolve.v3_gold.r62_target_offline \
  --source "${R62_SOURCE:-$AEVOLVE_ROOT/artifacts/r62_target_llama8b_4replicas}" \
  --output "${R62_OUTPUT:-$AEVOLVE_ROOT/artifacts/r62_target_llama8b_offline_format}"

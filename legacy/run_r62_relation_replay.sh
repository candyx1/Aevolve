#!/usr/bin/env bash
set -Eeuo pipefail
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" python -m Aevolve.v3_gold.r62_relation_replay \
 --source "${R62_SOURCE:-$AEVOLVE_ROOT/artifacts/r62_llama_iteration1}" \
 --output "${R62_OUTPUT:-$AEVOLVE_ROOT/artifacts/r62_llama_iteration1_close_allowed}"

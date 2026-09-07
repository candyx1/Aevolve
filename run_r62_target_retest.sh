#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
timeout --signal=TERM --kill-after=30s "${R62_SECONDS:-7200}s" \
  conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" \
  python -m Aevolve.v3_gold.r62_target_retest \
  --source "${R62_SOURCE:-$AEVOLVE_ROOT/artifacts/r62_pro_editor}" \
  --output "${R62_OUTPUT:-$AEVOLVE_ROOT/artifacts/r62_target_concise_tp2}"

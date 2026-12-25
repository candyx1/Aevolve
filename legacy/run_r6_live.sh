#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
export R6_MANAGED_SERVICES="${R6_MANAGED_SERVICES:-1}"
: "${R6_CONFIG:?Set R6_CONFIG to the reviewed live config JSON}"
timeout --signal=TERM --kill-after=30s "${R6_SECONDS:-7200}s" \
  conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" \
  python -m Aevolve.v3_gold.r6_pilot --config "$R6_CONFIG" \
  --seeds "${R6_SEEDS:-$AEVOLVE_ROOT/artifacts/regenerate_anchorpool_v3_reliability_r2_seed42/lineages/COMB_ENUM+PROBABILITY/seeds}" \
  --output "${R6_OUTPUT:-$AEVOLVE_ROOT/artifacts/v3_r6_live_seed42}"

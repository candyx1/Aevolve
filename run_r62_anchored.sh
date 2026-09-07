#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
export R6_MANAGED_SERVICES="${R6_MANAGED_SERVICES:-1}"
args=(--stage "${R62_STAGE:-pool}" --mode "${R62_MODE:-easy}"
  --output "${R62_OUTPUT:-$AEVOLVE_ROOT/artifacts/r62_anchored}"
  --source "${R62_SOURCE:-$AEVOLVE_ROOT/artifacts/v3_r6_live_seed42/evaluations/measurements}"
  --config "${R6_CONFIG:-$AEVOLVE_ROOT/r6_live.json}" --variant "${R62_VARIANT:-full}" --iterations "${R62_ITERATIONS:-3}")
[[ -z "${R62_POOL:-}" ]] || args+=(--pool "$R62_POOL")
[[ -z "${R62_PROGRAM:-}" ]] || args+=(--program "$R62_PROGRAM")
[[ -z "${R62_FIXTURES:-}" ]] || args+=(--fixtures "$R62_FIXTURES")
[[ -z "${R62_PARENT_RECORDS:-}" ]] || args+=(--parent-records "$R62_PARENT_RECORDS")
timeout --signal=TERM --kill-after=30s "${R62_SECONDS:-7200}s" \
  conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" \
  python -m Aevolve.v3_gold.r62_cli "${args[@]}"

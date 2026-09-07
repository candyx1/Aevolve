#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
export R6_MANAGED_SERVICES="${R6_MANAGED_SERVICES:-1}"
args=(--stage "${R61_STAGE:-audit}" --output "${R61_OUTPUT:-$AEVOLVE_ROOT/artifacts/v3_r61_optimizer_trace_seed42}"
  --parent-root "${R61_PARENT:-$AEVOLVE_ROOT/artifacts/v3_r6_live_seed42/evaluations/measurements}")
if [[ "${R61_STAGE:-audit}" != "audit" ]]; then
  args+=(--config "${R6_CONFIG:-$AEVOLVE_ROOT/r6_live.json}")
fi
timeout --signal=TERM --kill-after=30s "${R61_SECONDS:-7200}s" \
  conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" \
  python -m Aevolve.v3_gold.r61_smoke "${args[@]}"

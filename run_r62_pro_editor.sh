#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
args=(--config "${R6_CONFIG:-$AEVOLVE_ROOT/r6_live.json}"
  --source "${R62_SOURCE:-$AEVOLVE_ROOT/artifacts/r62_anchored}"
  --output "${R62_OUTPUT:-$AEVOLVE_ROOT/artifacts/r62_pro_editor}"
  --thinking "${PRO_THINKING:-enabled}" --effort "${PRO_EFFORT:-high}"
  --max-tokens "${PRO_MAX_TOKENS:-32768}")
[[ "${PRO_AUDIT:-0}" != 1 ]] || args+=(--audit)
timeout --signal=TERM --kill-after=30s "${R62_SECONDS:-7200}s" \
  conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" \
  python -m Aevolve.v3_gold.r62_pro_editor "${args[@]}"

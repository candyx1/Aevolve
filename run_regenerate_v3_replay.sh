#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

# No editor, GPUs, new proposals or gold solves. Default is fully offline.
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
OPENEVOLVE_ENV="${OPENEVOLVE_ENV:-ai4ai}"
REPLAY_SOURCE="${REPLAY_SOURCE:-$AEVOLVE_ROOT/artifacts/regenerate_anchorpool_v3_reliability_r2_seed42/lineages/COMB_ENUM+PROBABILITY/reliability}"
args=()
suffix=gold_replay
if [[ "${RECHECK_STRUCTURE:-0}" == "1" ]]; then
  if [[ "${ALLOW_PAID_API:-0}" != "1" ]]; then
    echo "Structure recheck requires ALLOW_PAID_API=1." >&2
    exit 2
  fi
  args+=(--recheck-structure --allow-paid-api)
  suffix=structure_recheck
fi
if [[ "${RESUME:-0}" == "1" ]]; then
  args+=(--resume)
fi
REPLAY_OUTPUT="${REPLAY_OUTPUT:-$AEVOLVE_ROOT/artifacts/v3_r4_$suffix}"
PACKAGE_PARENT="$(dirname "$AEVOLVE_ROOT")"
env PYTHONPATH="$PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -m Aevolve.v3_gold.replay \
    --source "$REPLAY_SOURCE" \
    --output "$REPLAY_OUTPUT" \
    --verifier-api-base "${VERIFIER_API_BASE:-https://api.deepseek.com/v1}" \
    --verifier-model "${VERIFIER_MODEL:-deepseek-v4-flash}" \
    --verifier-max-tokens "${VERIFIER_MAX_TOKENS:-16384}" \
    --provider-epoch "${PROVIDER_EPOCH:-2026-09-05-flash0731-observed-not-pinned}" \
    "${args[@]}" "$@"

#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" \
  python -m Aevolve.v3_gold.r6_replay \
  --parent "${R4_PARENT:-$AEVOLVE_ROOT/artifacts/v3_r4_kbu_gradient_dual_vllm_seed42}" \
  --report "${R4_REPORT:-$AEVOLVE_ROOT/artifacts/v3_r4_structure_recheck/replay_report.json}" \
  --seeds "${R6_SEEDS:-$AEVOLVE_ROOT/artifacts/regenerate_anchorpool_v3_reliability_r2_seed42/lineages/COMB_ENUM+PROBABILITY/seeds}" \
  --output "${R6_OUTPUT:-$AEVOLVE_ROOT/artifacts/v3_r6_behavioral_difficulty_seed42}" --resume

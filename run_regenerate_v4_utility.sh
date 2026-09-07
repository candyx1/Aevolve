#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

# Fixed R4 candidates only. No editor, verifier API, gold API or model training.
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
EVALTREE_ROOT="${EVALTREE_ROOT:-$HOME/EvalTree}"
OPENEVOLVE_ENV="${OPENEVOLVE_ENV:-ai4ai}"
TARGET_MODEL_DIR="${TARGET_MODEL_DIR:-$HOME/models}"
TARGET_GPUS="${TARGET_GPUS:-0,1}"
TARGET_PORT="${TARGET_PORT:-8004}"
TARGET_SERVED_MODEL="${TARGET_SERVED_MODEL:-qwen-target-gradient}"
UTILITY_REPORT="${UTILITY_REPORT:-$AEVOLVE_ROOT/artifacts/v3_r4_structure_recheck/replay_report.json}"
UTILITY_CONTEXT="${UTILITY_CONTEXT:-$AEVOLVE_ROOT/artifacts/regenerate_anchorpool_v3_reliability_r2_seed42/lineages/COMB_ENUM+PROBABILITY/lineage_context.json}"
UTILITY_OUTPUT="${UTILITY_OUTPUT:-$AEVOLVE_ROOT/artifacts/v3_r4_kbu_gradient_seed42}"
PACKAGE_PARENT="$(dirname "$AEVOLVE_ROOT")"
export PYTHONPATH="$PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}"
common=(--report "$UTILITY_REPORT" --lineage-context "$UTILITY_CONTEXT"
  --dataset "$EVALTREE_ROOT/Datasets/SyntheticMath400/dataset.jsonl"
  --output "$UTILITY_OUTPUT" --api-base "http://127.0.0.1:$TARGET_PORT/v1"
  --target-model "$TARGET_SERVED_MODEL" --kbu-samples "${KBU_SAMPLES:-8}"
  --target-max-tokens "${TARGET_MAX_TOKENS:-8192}" --seed "${SEED:-42}"
  --q-low "${KBU_Q_LOW:-0.25}" --q-high "${KBU_Q_HIGH:-0.75}")
resume=()
if [[ -n "${KBU_RESULTS:-}" ]]; then common+=(--kbu-results "$KBU_RESULTS"); fi
if [[ "${RESUME:-0}" == "1" ]]; then resume+=(--resume); fi

# Freeze selection/probe and check directories before reserving GPU memory.
conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -m Aevolve.v3_gold.utility "${common[@]}" --dry-run "${resume[@]}"
if [[ "${DRY_RUN:-0}" == "1" ]]; then exit 0; fi
if [[ ! -f "$TARGET_MODEL_DIR/config.json" ]]; then
  echo "TARGET_MODEL_DIR must point to the target checkpoint: $TARGET_MODEL_DIR" >&2
  exit 2
fi
if curl -fsS --max-time 2 "http://127.0.0.1:$TARGET_PORT/v1/models" >/dev/null 2>&1; then
  echo "Port $TARGET_PORT already serves a model; refusing to take ownership." >&2
  exit 2
fi
mkdir -p "$UTILITY_OUTPUT/logs"
worker_pgid=""
cleanup() {
  status=$?
  trap - EXIT
  if [[ -n "$worker_pgid" ]] && kill -0 -- "-$worker_pgid" 2>/dev/null; then
    kill -TERM -- "-$worker_pgid" 2>/dev/null || true
    for ((i=0; i<30; i++)); do
      if ! kill -0 -- "-$worker_pgid" 2>/dev/null; then break; fi
      sleep 1
    done
    if kill -0 -- "-$worker_pgid" 2>/dev/null; then
      kill -KILL -- "-$worker_pgid" 2>/dev/null || true
    fi
  fi
  return "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Starting target/gradient worker on GPU(s) $TARGET_GPUS; log: $UTILITY_OUTPUT/logs/target_gradient.log" >&2
setsid env CUDA_VISIBLE_DEVICES="$TARGET_GPUS" \
  conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -m Aevolve.v1_gradient_worker --model "$TARGET_MODEL_DIR" \
    --served-model-name "$TARGET_SERVED_MODEL" --port "$TARGET_PORT" \
    --max-model-len "${TARGET_MAX_MODEL_LEN:-16384}" \
    --max-length "${GRADIENT_MAX_LENGTH:-4096}" \
    --lora-rank "${LORA_RANK:-64}" --lora-alpha "${LORA_ALPHA:-128}" \
    --lora-dropout "${LORA_DROPOUT:-0.05}" \
    --target-modules "${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj}" \
    --seed "${SEED:-42}" --strict-gradient \
    >"$UTILITY_OUTPUT/logs/target_gradient.log" 2>&1 &
worker_pgid=$!
deadline=$((SECONDS + ${WORKER_START_TIMEOUT:-900}))
while (( SECONDS < deadline )); do
  if curl -fsS --max-time 3 "http://127.0.0.1:$TARGET_PORT/v1/utility-config" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$worker_pgid" 2>/dev/null; then
    tail -n 80 "$UTILITY_OUTPUT/logs/target_gradient.log" >&2
    exit 1
  fi
  sleep 2
done
if ! curl -fsS --max-time 3 "http://127.0.0.1:$TARGET_PORT/v1/utility-config" >/dev/null 2>&1; then
  echo "Target/gradient worker did not become ready." >&2
  exit 1
fi
conda run --no-capture-output -n "$OPENEVOLVE_ENV" \
  python -m Aevolve.v3_gold.utility "${common[@]}" --resume

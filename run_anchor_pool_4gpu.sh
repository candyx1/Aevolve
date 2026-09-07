#!/usr/bin/env bash
set -Eeuo pipefail

# One-time MATH L3/L4 anchor construction. Four independent Qwen3-14B
# instances each own one GPU and jointly execute the four fixed rollouts.
export OPENEVOLVE_ENV="${OPENEVOLVE_ENV:-ai4ai}"
export VLLM_ENV="${VLLM_ENV:-vllm-cu128}"
export AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export AEVOLVE_PACKAGE_PARENT="$(dirname "$AEVOLVE_ROOT")"
export EVALTREE_ROOT="${EVALTREE_ROOT:-$HOME/EvalTree}"
export ANCHOR_ROOT="${ANCHOR_ROOT:-$AEVOLVE_ROOT/data/anchors/math_l34_qwen14b_pilot_v1}"
export ANCHOR_CONFIG="${ANCHOR_CONFIG:-$AEVOLVE_ROOT/configs/anchors/math_l34_qwen14b.yaml}"
export TARGET_MODEL_DIR="${TARGET_MODEL_DIR:-$HOME/models}"
export TARGET_SERVED_MODEL="${TARGET_SERVED_MODEL:-Qwen3-14B-anchor}"
export TARGET_CHECKPOINT_REVISION="${TARGET_CHECKPOINT_REVISION:-local_path:$TARGET_MODEL_DIR}"
export ANCHOR_SCREEN_LIMIT="${ANCHOR_SCREEN_LIMIT:-480}"
export ANCHOR_TARGET_MAX_TOKENS="${ANCHOR_TARGET_MAX_TOKENS:-6144}"
export ANCHOR_WORKERS_PER_SERVER="${ANCHOR_WORKERS_PER_SERVER:-8}"
export ANCHOR_BUNDLE_COUNT="${ANCHOR_BUNDLE_COUNT:-3}"
export ANCHOR_EVAL_BUNDLES_PER_PROGRAM="${ANCHOR_EVAL_BUNDLES_PER_PROGRAM:-2}"
export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-8}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.95}"
export VLLM_START_TIMEOUT="${VLLM_START_TIMEOUT:-600}"

[[ -d "$TARGET_MODEL_DIR" ]] || { echo "Qwen3-14B checkpoint not found: $TARGET_MODEL_DIR" >&2; exit 2; }
mkdir -p "$ANCHOR_ROOT/logs" "$ANCHOR_ROOT/processed" "$ANCHOR_ROOT/reports"

run_anchor() {
  env PYTHONPATH="$AEVOLVE_PACKAGE_PARENT${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -n "$OPENEVOLVE_ENV" python -m Aevolve.anchors --config "$ANCHOR_CONFIG" "$@"
}

# CPU-only stages run before reserving GPU memory.
if [[ ! -s "$ANCHOR_ROOT/processed/math_train_ingested.jsonl" ]]; then
  if [[ -n "${MATH_SOURCE:-}" ]]; then
    [[ -f "$MATH_SOURCE" ]] || { echo "MATH_SOURCE not found: $MATH_SOURCE" >&2; exit 2; }
    run_anchor ingest-math --input "$MATH_SOURCE" --output "$ANCHOR_ROOT/processed/math_train_ingested.jsonl"
  elif [[ -f "$AEVOLVE_ROOT/data/math/annotated_train.jsonl" ]]; then
    run_anchor ingest-math --input "$AEVOLVE_ROOT/data/math/annotated_train.jsonl" --output "$ANCHOR_ROOT/processed/math_train_ingested.jsonl"
  else
    echo "MATH_SOURCE is unset; loading qwedsacf/competition_math train through Hugging Face." >&2
    run_anchor ingest-math --dataset-id qwedsacf/competition_math --output "$ANCHOR_ROOT/processed/math_train_ingested.jsonl"
  fi
fi
FILTER_ARGS=(static-filter --input "$ANCHOR_ROOT/processed/math_train_ingested.jsonl" \
  --output "$ANCHOR_ROOT/processed/math_anchor_candidates.jsonl" \
  --report "$ANCHOR_ROOT/reports/static_filter.json" \
  --limit "$ANCHOR_SCREEN_LIMIT" --seed 42)
if [[ -f "$EVALTREE_ROOT/Datasets/SyntheticMath400/dataset.jsonl" ]]; then
  FILTER_ARGS+=(--exclude-dataset "$EVALTREE_ROOT/Datasets/SyntheticMath400/dataset.jsonl")
fi
run_anchor "${FILTER_ARGS[@]}"

# Parser v1 used math-verify's signal-based timeout inside worker threads. If a
# complete raw cache from that version exists, repair its judgments locally;
# never spend another 1920 target generations for a grading-only bug.
if [[ -s "$ANCHOR_ROOT/behavior_trials.jsonl" && -s "$ANCHOR_ROOT/target_protocol.json" ]] \
  && grep -q 'balanced_final_answer_v1' "$ANCHOR_ROOT/target_protocol.json"; then
  echo "Regrading cached anchor responses with the thread-safe parser (no model calls)." >&2
  run_anchor regrade-target \
    --input "$ANCHOR_ROOT/processed/math_anchor_candidates.jsonl" \
    --trial-cache "$ANCHOR_ROOT/behavior_trials.jsonl" \
    --summary-output "$ANCHOR_ROOT/behavior_summary.jsonl"
fi

declare -a PIDS=()
cleanup() {
  local code=$? pid
  trap - EXIT
  for pid in "${PIDS[@]:-}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  sleep 2
  for pid in "${PIDS[@]:-}"; do kill -KILL -- "-$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; done
  echo "Owned anchor-screen vLLM services stopped." >&2
  return "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for gpu in 0 1 2 3; do
  port=$((8010 + gpu))
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
    echo "Port $port is already occupied; refusing to own/stop an unknown service." >&2; exit 2
  fi
  log="$ANCHOR_ROOT/logs/target_gpu${gpu}.log"
  echo "Starting independent Qwen3-14B anchor target on GPU $gpu, port $port" >&2
  setsid env CUDA_VISIBLE_DEVICES="$gpu" conda run --no-capture-output -n "$VLLM_ENV" \
    python -m vllm.entrypoints.openai.api_server \
      --model "$TARGET_MODEL_DIR" --served-model-name "$TARGET_SERVED_MODEL" \
      --port "$port" --tensor-parallel-size 1 --max-model-len 8192 \
      --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
      >"$log" 2>&1 &
  PIDS+=("$!")
done

for gpu in 0 1 2 3; do
  port=$((8010 + gpu)); pid="${PIDS[$gpu]}"; deadline=$((SECONDS + VLLM_START_TIMEOUT))
  while ! curl -fsS --max-time 3 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -n 160 "$ANCHOR_ROOT/logs/target_gpu${gpu}.log" >&2; exit 1; fi
    (( SECONDS < deadline )) || { tail -n 160 "$ANCHOR_ROOT/logs/target_gpu${gpu}.log" >&2; exit 1; }
    sleep 2
  done
done

ENDPOINT_ARGS=(--target-base-url http://127.0.0.1:8010/v1 --target-base-url http://127.0.0.1:8011/v1 --target-base-url http://127.0.0.1:8012/v1 --target-base-url http://127.0.0.1:8013/v1)
run_anchor screen-target \
  --input "$ANCHOR_ROOT/processed/math_anchor_candidates.jsonl" \
  --trial-cache "$ANCHOR_ROOT/behavior_trials.jsonl" \
  --summary-output "$ANCHOR_ROOT/behavior_summary.jsonl" \
  "${ENDPOINT_ARGS[@]}" --model "$TARGET_SERVED_MODEL" \
  --checkpoint-revision "$TARGET_CHECKPOINT_REVISION" \
  --max-tokens "$ANCHOR_TARGET_MAX_TOKENS" --workers-per-endpoint "$ANCHOR_WORKERS_PER_SERVER"

TAG_ARGS=(--tagger-base-url http://127.0.0.1:8010/v1 --tagger-base-url http://127.0.0.1:8011/v1 --tagger-base-url http://127.0.0.1:8012/v1 --tagger-base-url http://127.0.0.1:8013/v1)
run_anchor tag-skills \
  --input "$ANCHOR_ROOT/processed/math_anchor_candidates.jsonl" \
  --behavior "$ANCHOR_ROOT/behavior_summary.jsonl" \
  --output "$ANCHOR_ROOT/skill_annotations.jsonl" \
  "${TAG_ARGS[@]}" --model "$TARGET_SERVED_MODEL" \
  --checkpoint-revision "$TARGET_CHECKPOINT_REVISION" --workers-per-endpoint 4

run_anchor build-pools --source "$ANCHOR_ROOT/processed/math_anchor_candidates.jsonl" \
  --behavior "$ANCHOR_ROOT/behavior_summary.jsonl" --skills "$ANCHOR_ROOT/skill_annotations.jsonl" \
  --output-dir "$ANCHOR_ROOT/atomic_pools" --clusters 8 --seed 42
run_anchor build-bundles --pool-dir "$ANCHOR_ROOT/atomic_pools" \
  --output-dir "$ANCHOR_ROOT/bundles" --bundle-count "$ANCHOR_BUNDLE_COUNT" \
  --evaluation-bundles-per-program "$ANCHOR_EVAL_BUNDLES_PER_PROGRAM" --seed 1000
PREFLIGHT_ARGS=(preflight --anchor-root "$ANCHOR_ROOT")
if [[ -f "$EVALTREE_ROOT/Datasets/SyntheticMath400/dataset.jsonl" ]]; then
  PREFLIGHT_ARGS+=(--heldout-dataset "$EVALTREE_ROOT/Datasets/SyntheticMath400/dataset.jsonl")
fi
run_anchor "${PREFLIGHT_ARGS[@]}"
run_anchor report --anchor-root "$ANCHOR_ROOT" --output "$ANCHOR_ROOT/reports/anchor_report.md"
echo "Anchor pool ready: $ANCHOR_ROOT" >&2

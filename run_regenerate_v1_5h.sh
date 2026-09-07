#!/usr/bin/env bash
set -Eeuo pipefail

# Exploratory framework-validation budget for the reference 4x RTX 5090 host.
# Four seed tracks x (initial + 2 mutations) x 16 attempted generations.
export AEVOLVE_PIPELINE_MODE=regenerate_v1
export OUTPUT_DIR="${OUTPUT_DIR:-$HOME/Aevolve/artifacts/regenerate_v1_5h_seed42}"
export ITERATIONS="${ITERATIONS:-2}"
export NUM_ISLANDS="${NUM_ISLANDS:-2}"
export MAX_SEEDS="${MAX_SEEDS:-4}"
export ATTEMPTED_CANDIDATES="${ATTEMPTED_CANDIDATES:-16}"
export KBU_SAMPLES="${KBU_SAMPLES:-8}"
export MIN_BOUNDARY_COUNT="${MIN_BOUNDARY_COUNT:-4}"
export GRADIENT_SUBSET_SIZE="${GRADIENT_SUBSET_SIZE:-4}"
export BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-200}"
export EDITOR_WORKERS="${EDITOR_WORKERS:-4}"
export TARGET_WORKERS="${TARGET_WORKERS:-4}"

exec "$(dirname "$0")/run_v1_with_vllm.sh" "$@"

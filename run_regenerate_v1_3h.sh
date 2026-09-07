#!/usr/bin/env bash
set -Eeuo pipefail

# Exploratory framework-validation budget for the reference 4x RTX 5090 host.
# Four scientific A+B lineages x one seed track x (initial + one mutation)
# x eight attempted generations = 64 attempted candidates. The separate MATH
# screening stage is cached and does not consume this repeated-run budget.
export AEVOLVE_PIPELINE_MODE=regenerate_v1
export OUTPUT_DIR="${OUTPUT_DIR:-$HOME/Aevolve/artifacts/regenerate_v1_3h_evaltree_reuse_seed42}"
export ITERATIONS="${ITERATIONS:-1}"
export NUM_ISLANDS="${NUM_ISLANDS:-1}"
export MAX_LINEAGES="${MAX_LINEAGES:-4}"
export MAX_SEEDS="${MAX_SEEDS:-1}"
export ATTEMPTED_CANDIDATES="${ATTEMPTED_CANDIDATES:-8}"
export KBU_SAMPLES="${KBU_SAMPLES:-8}"
export USE_REMOTE_VERIFIER="${USE_REMOTE_VERIFIER:-1}"
export REMOTE_VERIFIER_API_BASE="${REMOTE_VERIFIER_API_BASE:-https://api.deepseek.com/v1}"
export REMOTE_VERIFIER_MODEL="${REMOTE_VERIFIER_MODEL:-deepseek-v4-flash}"
export EDITOR_MAX_MODEL_LEN="${EDITOR_MAX_MODEL_LEN:-32768}"
export VERIFIER_MAX_MODEL_LEN="${VERIFIER_MAX_MODEL_LEN:-32768}"
export EDITOR_MAX_TOKENS="${EDITOR_MAX_TOKENS:-16384}"
export VERIFIER_MAX_TOKENS="${VERIFIER_MAX_TOKENS:-16384}"
export TARGET_MAX_MODEL_LEN="${TARGET_MAX_MODEL_LEN:-8192}"
export TARGET_MAX_TOKENS="${TARGET_MAX_TOKENS:-6144}"
export MIN_BOUNDARY_COUNT="${MIN_BOUNDARY_COUNT:-2}"
export GRADIENT_SUBSET_SIZE="${GRADIENT_SUBSET_SIZE:-3}"
export BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-100}"
export INVALID_PATCH_RETRIES="${INVALID_PATCH_RETRIES:-2}"
export EDITOR_ATTEMPTS_PER_SOURCE="${EDITOR_ATTEMPTS_PER_SOURCE:-2}"
export EDITOR_WORKERS="${EDITOR_WORKERS:-4}"
export TARGET_WORKERS="${TARGET_WORKERS:-4}"
export ANCHOR_ROOT="${ANCHOR_ROOT:-$HOME/Aevolve/data/anchors/math_l34_qwen14b_pilot_v1}"
export EVALUATION_BUNDLES_PER_PROGRAM="${EVALUATION_BUNDLES_PER_PROGRAM:-2}"

exec "$(dirname "$0")/run_v1_with_vllm.sh" "$@"

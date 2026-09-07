#!/usr/bin/env bash
set -Eeuo pipefail
export R62_TARGET_PROFILE=llama8b
export TARGET_MODEL_DIR="${TARGET_MODEL_DIR:-$HOME/new_models/Meta-Llama-3.1-8B-Instruct}"
export TARGET_MAX_NUM_SEQS="${TARGET_MAX_NUM_SEQS:-32}"
export R62_OUTPUT="${R62_OUTPUT:-${AEVOLVE_ROOT:-$HOME/Aevolve}/artifacts/r62_target_llama8b_4replicas}"
bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_r62_target_retest.sh"

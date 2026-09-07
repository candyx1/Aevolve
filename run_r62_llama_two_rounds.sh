#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
AEVOLVE_ROOT="${AEVOLVE_ROOT:-$HOME/Aevolve}"
export PYTHONPATH="$(dirname "$AEVOLVE_ROOT")${PYTHONPATH:+:$PYTHONPATH}"
export R62_TARGET_PROFILE=llama8b
export TARGET_MODEL_DIR="${TARGET_MODEL_DIR:-$HOME/new_models/Meta-Llama-3.1-8B-Instruct}"
export TARGET_MAX_NUM_SEQS="${TARGET_MAX_NUM_SEQS:-32}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
timeout --signal=TERM --kill-after=30s "${R62_SECONDS:-7200}s" \
 conda run --no-capture-output -n "${OPENEVOLVE_ENV:-ai4ai}" python -m Aevolve.v3_gold.r62_two_rounds \
 --source "${R62_SOURCE:-$AEVOLVE_ROOT/artifacts/r62_llama_iteration1}" \
 --config "${R6_CONFIG:-$AEVOLVE_ROOT/r6_live.json}" \
 --output "${R62_OUTPUT:-$AEVOLVE_ROOT/artifacts/r62_llama_two_rounds}" "$@"

#!/usr/bin/env bash
# Day 2 driver: runs Phase 2B (train A2/A3/A4 + clean Cityscapes val) and then
# Phase 2C (BDD100K val + synthetic weather sweep for all seven models).
# Both phases skip outputs that already exist, so rerunning resumes where it stopped.
# For runs on a pod with a time limit, call run_day2_train.sh / run_day2_eval.sh directly
# with a subset of ablations or models so each chunk stays under 35 minutes.
set -euo pipefail

REPO_DIR="${1:-/workspace/weather-seg}"
DATA_ROOT="${2:-/workspace/data}"
CKPT_ROOT="${3:-/workspace/checkpoints}"
OUT_DIR="${4:-/workspace/artifacts/day2_ablations}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "${SCRIPT_DIR}/run_day2_train.sh" "A2 A3 A4" "${REPO_DIR}" "${DATA_ROOT}" "${CKPT_ROOT}" "${OUT_DIR}"
bash "${SCRIPT_DIR}/run_day2_eval.sh" "A1 A2 A3 A4 segformer_b5 mask2former_swin_l eomt_large" \
  "${REPO_DIR}" "${DATA_ROOT}" "${CKPT_ROOT}" "${OUT_DIR}"

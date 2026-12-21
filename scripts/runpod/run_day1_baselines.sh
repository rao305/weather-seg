#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${1:-/workspace/weather-seg}"
DATA_ROOT="${2:-/workspace/data}"
OUT_DIR="${3:-/workspace/artifacts/day1_baselines}"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"

mkdir -p "${OUT_DIR}"

for MODEL in segformer_b0 segformer_b5 mask2former_swin_l eomt_large; do
  echo "=== Evaluating ${MODEL} on clean Cityscapes val ==="
  "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py"     --model "${MODEL}"     --dataset cityscapes     --data-dir "${DATA_ROOT}/cityscapes"     --split validation     --output "${OUT_DIR}/${MODEL}_cityscapes_clean.json"

  echo "=== Evaluating ${MODEL} on Cityscapes synthetic weather sweep ==="
  "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py"     --model "${MODEL}"     --dataset cityscapes_sweep     --data-dir "${DATA_ROOT}/cityscapes"     --split validation     --output "${OUT_DIR}/${MODEL}_cityscapes_sweep.json"

  echo "=== Evaluating ${MODEL} on zero-shot BDD100K val ==="
  "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py"     --model "${MODEL}"     --dataset bdd100k     --data-dir "${DATA_ROOT}/bdd100k"     --split val     --output "${OUT_DIR}/${MODEL}_bdd100k_val.json"
done

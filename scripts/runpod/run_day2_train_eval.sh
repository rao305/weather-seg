#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${1:-/workspace/weather-seg}"
DATA_ROOT="${2:-/workspace/data}"
CKPT_ROOT="${3:-/workspace/checkpoints}"
OUT_DIR="${4:-/workspace/artifacts/day2_ablations}"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"

for PAIR in "A2:no_aug" "A3:weather_aug" "A4:weather_aug_distill"; do
  TAG="${PAIR%%:*}"
  MODE="${PAIR##*:}"
  echo "=== Training ${TAG} (${MODE}) ==="
  "${PYTHON_BIN}" "${REPO_DIR}/scripts/train.py"     --data-dir "${DATA_ROOT}/cityscapes"     --ablation "${MODE}"     --epochs 20     --batch-size 4     --amp-dtype bf16     --output-dir "${CKPT_ROOT}/${TAG}_${MODE}"

  CKPT="${CKPT_ROOT}/${TAG}_${MODE}/last.pt"
  if [ -f "${CKPT_ROOT}/${TAG}_${MODE}/best.pt" ]; then
    CKPT="${CKPT_ROOT}/${TAG}_${MODE}/best.pt"
  fi

  "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py"     --model segformer_b0 --checkpoint "${CKPT}"     --dataset cityscapes --data-dir "${DATA_ROOT}/cityscapes" --split validation     --output "${OUT_DIR}/${TAG}_cityscapes_clean.json"

  "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py"     --model segformer_b0 --checkpoint "${CKPT}"     --dataset cityscapes_sweep --data-dir "${DATA_ROOT}/cityscapes" --split validation     --output "${OUT_DIR}/${TAG}_cityscapes_sweep.json"

  "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py"     --model segformer_b0 --checkpoint "${CKPT}"     --dataset bdd100k --data-dir "${DATA_ROOT}/bdd100k" --split val     --output "${OUT_DIR}/${TAG}_bdd100k_val.json"
done

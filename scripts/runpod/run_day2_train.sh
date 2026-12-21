#!/usr/bin/env bash
# Phase 2B: train the A2/A3/A4 SegFormer-B0 ablations and score them on clean Cityscapes val.
# Usage: run_day2_train.sh [ablations] [repo_dir] [data_root] [ckpt_root] [out_dir]
#   ablations: space-separated subset of "A2 A3 A4" (default all three), so the phase can
#   be split into chunks that each finish well under 35 minutes.
set -euo pipefail

ABLATIONS="${1:-A2 A3 A4}"
REPO_DIR="${2:-/workspace/weather-seg}"
DATA_ROOT="${3:-/workspace/data}"
CKPT_ROOT="${4:-/workspace/checkpoints}"
OUT_DIR="${5:-/workspace/artifacts/day2_ablations}"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"

# shellcheck source=/dev/null
[ -f /workspace/.venv/env.sh ] && . /workspace/.venv/env.sh
# shellcheck source=/dev/null
[ -f "${REPO_DIR}/.venv/env.sh" ] && . "${REPO_DIR}/.venv/env.sh"

EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-4}"
DEV_EVAL_EVERY="${DEV_EVAL_EVERY:-2}"
WINDOW_BATCH_SIZE="${WINDOW_BATCH_SIZE:-6}"

mkdir -p "${CKPT_ROOT}" "${OUT_DIR}"

declare -A MODES=([A2]="no_aug" [A3]="weather_aug" [A4]="weather_aug_distill")

for TAG in ${ABLATIONS}; do
  MODE="${MODES[${TAG}]:-}"
  if [ -z "${MODE}" ]; then
    echo "Unknown ablation '${TAG}'; expected A2, A3, or A4" >&2
    exit 1
  fi
  RUN_DIR="${CKPT_ROOT}/${TAG}_${MODE}"

  echo "=== Training ${TAG} (${MODE}) ==="
  "${PYTHON_BIN}" "${REPO_DIR}/scripts/train.py" \
    --data-dir "${DATA_ROOT}/cityscapes" \
    --ablation "${MODE}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --amp-dtype bf16 \
    --dev-eval-every "${DEV_EVAL_EVERY}" \
    --resume --skip-existing \
    --output-dir "${RUN_DIR}"

  CKPT="${RUN_DIR}/best.pt"
  if [ ! -f "${CKPT}" ]; then
    CKPT="${RUN_DIR}/last.pt"
  fi

  echo "=== Evaluating ${TAG} on clean Cityscapes val (${CKPT}) ==="
  "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py" \
    --model segformer_b0 --checkpoint "${CKPT}" \
    --dataset cityscapes --data-dir "${DATA_ROOT}/cityscapes" --split validation \
    --window-batch-size "${WINDOW_BATCH_SIZE}" --amp auto --skip-existing \
    --output "${OUT_DIR}/${TAG}_cityscapes_clean.json"
done

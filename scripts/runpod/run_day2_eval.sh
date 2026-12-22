#!/usr/bin/env bash
# Phase 2C: score all seven models on zero-shot BDD100K val and the synthetic weather sweep.
# Usage: run_day2_eval.sh [models] [repo_dir] [data_root] [ckpt_root] [out_dir]
#   models: space-separated subset of
#     "A1 A2 A3 A4 segformer_b5 mask2former_swin_l eomt_large" (default all seven).
# Environment overrides:
#   DATASETS="bdd100k cityscapes_sweep"  which evaluations to run
#   SWEEP_MAX_IMAGES=""                  deterministic strided sweep subset (default: all 500)
#   SWEEP_CONDITIONS=""                  e.g. "fog night" to split the sweep into chunks
#   SWEEP_CACHE_DIR=""                   directory of cached sweep PNGs (see precache_weather_sweep.py)
#   WINDOW_BATCH_SIZE=6
set -euo pipefail

MODELS="${1:-A1 A2 A3 A4 segformer_b5 mask2former_swin_l eomt_large}"
REPO_DIR="${2:-/workspace/weather-seg}"
DATA_ROOT="${3:-/workspace/data}"
CKPT_ROOT="${4:-/workspace/checkpoints}"
OUT_DIR="${5:-/workspace/artifacts/day2_ablations}"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"

# shellcheck source=/dev/null
[ -f /workspace/.venv/env.sh ] && . /workspace/.venv/env.sh
# shellcheck source=/dev/null
[ -f "${REPO_DIR}/.venv/env.sh" ] && . "${REPO_DIR}/.venv/env.sh"

DATASETS="${DATASETS:-bdd100k cityscapes_sweep}"
WINDOW_BATCH_SIZE="${WINDOW_BATCH_SIZE:-6}"
SWEEP_MAX_IMAGES="${SWEEP_MAX_IMAGES:-}"
SWEEP_CONDITIONS="${SWEEP_CONDITIONS:-}"
SWEEP_CACHE_DIR="${SWEEP_CACHE_DIR:-}"
SLICES_JSON="${DATA_ROOT}/bdd100k_luminance_slices.json"

mkdir -p "${OUT_DIR}"

declare -A MODEL_KEYS=(
  [A1]="segformer_b0" [A2]="segformer_b0" [A3]="segformer_b0" [A4]="segformer_b0"
  [segformer_b5]="segformer_b5" [mask2former_swin_l]="mask2former_swin_l" [eomt_large]="eomt_large"
)
declare -A CKPT_DIRS=([A2]="A2_no_aug" [A3]="A3_weather_aug" [A4]="A4_weather_aug_distill")

for NAME in ${MODELS}; do
  MODEL_KEY="${MODEL_KEYS[${NAME}]:-}"
  if [ -z "${MODEL_KEY}" ]; then
    echo "Unknown model '${NAME}'" >&2
    exit 1
  fi

  CKPT_ARGS=()
  if [ -n "${CKPT_DIRS[${NAME}]:-}" ]; then
    RUN_DIR="${CKPT_ROOT}/${CKPT_DIRS[${NAME}]}"
    CKPT="${RUN_DIR}/best.pt"
    if [ ! -f "${CKPT}" ]; then
      CKPT="${RUN_DIR}/last.pt"
    fi
    if [ ! -f "${CKPT}" ]; then
      echo "Missing checkpoint for ${NAME}: ${RUN_DIR}/best.pt" >&2
      exit 1
    fi
    CKPT_ARGS=(--checkpoint "${CKPT}")
  fi

  COMMON=(--model "${MODEL_KEY}" "${CKPT_ARGS[@]}" --window-batch-size "${WINDOW_BATCH_SIZE}" --amp auto --skip-existing)

  for DATASET in ${DATASETS}; do
    case "${DATASET}" in
      bdd100k)
        SLICE_ARGS=()
        [ -f "${SLICES_JSON}" ] && SLICE_ARGS=(--luminance-slices "${SLICES_JSON}")
        echo "=== Evaluating ${NAME} on zero-shot BDD100K val ==="
        "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py" "${COMMON[@]}" \
          --dataset bdd100k --data-dir "${DATA_ROOT}/bdd100k" --split val "${SLICE_ARGS[@]}" \
          --output "${OUT_DIR}/${NAME}_bdd100k_val.json"
        ;;
      cityscapes_sweep)
        SWEEP_ARGS=()
        SUFFIX=""
        if [ -n "${SWEEP_MAX_IMAGES}" ]; then
          SWEEP_ARGS+=(--sweep-max-images "${SWEEP_MAX_IMAGES}")
          SUFFIX="_n${SWEEP_MAX_IMAGES}"
        fi
        if [ -n "${SWEEP_CACHE_DIR}" ]; then
          SWEEP_ARGS+=(--sweep-cache-dir "${SWEEP_CACHE_DIR}")
        fi
        if [ -n "${SWEEP_CONDITIONS}" ]; then
          # shellcheck disable=SC2206
          SWEEP_ARGS+=(--sweep-conditions ${SWEEP_CONDITIONS})
          SUFFIX="${SUFFIX}_$(echo "${SWEEP_CONDITIONS}" | tr ' ' '-')"
        fi
        echo "=== Evaluating ${NAME} on Cityscapes synthetic weather sweep ==="
        "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py" "${COMMON[@]}" \
          --dataset cityscapes_sweep --data-dir "${DATA_ROOT}/cityscapes" --split validation \
          "${SWEEP_ARGS[@]}" \
          --output "${OUT_DIR}/${NAME}_cityscapes_sweep${SUFFIX}.json"
        ;;
      cityscapes)
        echo "=== Evaluating ${NAME} on clean Cityscapes val ==="
        "${PYTHON_BIN}" "${REPO_DIR}/scripts/eval.py" "${COMMON[@]}" \
          --dataset cityscapes --data-dir "${DATA_ROOT}/cityscapes" --split validation \
          --output "${OUT_DIR}/${NAME}_cityscapes_clean.json"
        ;;
      *)
        echo "Unknown dataset '${DATASET}'" >&2
        exit 1
        ;;
    esac
  done
done

#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${1:-/workspace/weather-seg}"
DATA_ROOT="${2:-/workspace/data}"
A4_CKPT="${3:-/workspace/checkpoints/A4_weather_aug_distill/best.pt}"
OUT_DIR="${4:-/workspace/artifacts/day3_export_bench}"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"

mkdir -p "${OUT_DIR}/onnx" "${OUT_DIR}/bench"

echo "=== Exporting A4 to FP32, FP16, and static INT8 QDQ ONNX ==="
"${PYTHON_BIN}" "${REPO_DIR}/scripts/export_onnx.py"   --checkpoint "${A4_CKPT}"   --calib-data-dir "${DATA_ROOT}/cityscapes"   --calib-samples 200   --output-dir "${OUT_DIR}/onnx"

echo "=== Benchmarking PyTorch & ONNX Runtime latency (GPU + CPU, window + full frame) ==="
"${PYTHON_BIN}" "${REPO_DIR}/scripts/bench_latency.py"   --runtime pytorch --model segformer_b0 --checkpoint "${A4_CKPT}"   --device cuda --dtype fp32 --output "${OUT_DIR}/bench/b0_pt_cuda_fp32.json" --scope both

"${PYTHON_BIN}" "${REPO_DIR}/scripts/bench_latency.py"   --runtime pytorch --model segformer_b0 --checkpoint "${A4_CKPT}"   --device cpu --dtype fp32 --output "${OUT_DIR}/bench/b0_pt_cpu_fp32.json" --scope both

"${PYTHON_BIN}" "${REPO_DIR}/scripts/bench_latency.py"   --runtime onnxruntime --onnx-path "${OUT_DIR}/onnx/b0_hardened_fp16.onnx"   --provider CUDAExecutionProvider --output "${OUT_DIR}/bench/b0_ort_cuda_fp16.json" --scope both

"${PYTHON_BIN}" "${REPO_DIR}/scripts/bench_latency.py"   --runtime onnxruntime --onnx-path "${OUT_DIR}/onnx/b0_hardened_int8.onnx"   --provider CPUExecutionProvider --threads 4 --output "${OUT_DIR}/bench/b0_ort_cpu_int8.json" --scope both

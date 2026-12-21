#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${1:-/workspace/weather-seg}"
cd "${REPO_DIR}"

if command -v uv >/dev/null 2>&1; then
  uv venv .venv --python 3.11
  uv pip install --python .venv/bin/python -e ".[dev,train]"
else
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e ".[dev,train]"
fi

.venv/bin/python - <<'PY'
import torch, transformers, onnxruntime as ort
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Transformers:", transformers.__version__)
print("EoMT available:", hasattr(transformers, "EomtForUniversalSegmentation"))
print("ONNX Runtime:", ort.__version__, "Providers:", ort.get_available_providers())
PY

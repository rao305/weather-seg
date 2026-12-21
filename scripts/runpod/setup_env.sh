#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${1:-/workspace/weather-seg}"
cd "${REPO_DIR}"

# Persistent venv on the network volume when the repo lives under /workspace.
if [ -z "${VENV_DIR:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ]; then
    VENV_DIR="/workspace/.venv"
  else
    VENV_DIR="${REPO_DIR}/.venv"
  fi
fi

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv "${VENV_DIR}" --python 3.11
  else
    python3 -m venv "${VENV_DIR}"
  fi
fi
PYTHON_BIN="${VENV_DIR}/bin/python"

if command -v uv >/dev/null 2>&1; then
  PIP_INSTALL=(uv pip install --python "${PYTHON_BIN}")
else
  "${PYTHON_BIN}" -m pip install --upgrade pip
  PIP_INSTALL=("${PYTHON_BIN}" -m pip install)
fi

"${PIP_INSTALL[@]}" -e ".[dev,train]"
# transformers 5.x and datasets 4.x broke the tested Day 1 environment; keep compatible versions.
"${PIP_INSTALL[@]}" "transformers>=4.53.0,<5" "datasets>=2.20.0,<4"
# PyTorch 2.6 CUDA 12.4 wheels need cuDNN 9.1 at runtime on the RunPod images.
"${PIP_INSTALL[@]}" --force-reinstall --no-deps "nvidia-cudnn-cu12==9.1.0.70"

# Helper sourced before running Python: sets LD_LIBRARY_PATH for cuDNN 9 and HF_HOME.
CUDNN_LIB="$("${PYTHON_BIN}" -c 'import nvidia.cudnn, pathlib; print(pathlib.Path(nvidia.cudnn.__file__).parent / "lib")')"
{
  echo "# Source this file before running Python in the weather-seg venv."
  echo "export LD_LIBRARY_PATH=\"${CUDNN_LIB}\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}\""
  echo "export HF_HOME=\"\${HF_HOME:-/root/.cache/huggingface}\""
} > "${VENV_DIR}/env.sh"

# shellcheck source=/dev/null
. "${VENV_DIR}/env.sh"

"${PYTHON_BIN}" - <<'PY'
import torch, transformers, datasets, onnxruntime as ort
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("cuDNN:", torch.backends.cudnn.version())
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)
print("EoMT available:", hasattr(transformers, "EomtForUniversalSegmentation"))
print("ONNX Runtime:", ort.__version__, "Providers:", ort.get_available_providers())
PY

echo "Environment ready. Activate with: source ${VENV_DIR}/env.sh"

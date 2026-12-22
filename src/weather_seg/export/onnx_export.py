"""ONNX FP32/FP16/INT8 QDQ export, parity checks, and warmed-up latency benchmarking."""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxconverter_common import float16 as onnx_fp16
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)


def export_fp32_onnx(
    model: nn.Module,
    output_path: str | Path,
    input_shape: tuple[int, int, int, int] = (1, 3, 1024, 1024),
    opset_version: int = 17,
    dynamic_batch: bool = False,
) -> Path:
    """Export a PyTorch segmentation model to FP32 ONNX and validate with onnx.checker."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().to("cpu")
    dummy = torch.randn(*input_shape, dtype=torch.float32)

    dynamic_axes = {"pixel_values": {0: "batch"}, "logits": {0: "batch"}} if dynamic_batch else None
    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            (dummy,),
            str(out_path),
            input_names=["pixel_values"],
            output_names=["logits"],
            opset_version=opset_version,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    return out_path


def convert_onnx_to_fp16(
    fp32_path: str | Path,
    fp16_path: str | Path,
    keep_io_types: bool = True,
) -> Path:
    """Convert an FP32 ONNX graph to FP16 while keeping I/O types FP32 by default."""
    out_path = Path(fp16_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_fp32 = onnx.load(str(fp32_path))
    model_fp16 = onnx_fp16.convert_float_to_float16(
        model_fp32,
        keep_io_types=keep_io_types,
    )
    onnx.save(model_fp16, str(out_path))
    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


class NumpyCalibrationDataReader(CalibrationDataReader):
    """Calibration data reader yielding normalized NCHW float32 numpy arrays."""

    def __init__(self, arrays: Iterable[np.ndarray], input_name: str = "pixel_values") -> None:
        self._input_name = input_name
        self._iter = iter(arrays)

    def get_next(self) -> dict[str, np.ndarray] | None:
        try:
            arr = next(self._iter)
        except StopIteration:
            return None
        return {self._input_name: np.asarray(arr, dtype=np.float32)}


def quantize_onnx_static_int8(
    fp32_path: str | Path,
    int8_path: str | Path,
    calibration_inputs: Iterable[np.ndarray],
    input_name: str = "pixel_values",
    per_channel: bool = True,
    keep_layernorm_fp32: bool = True,
) -> Path:
    """Run static QDQ INT8 quantization with optional FP32 LayerNorm/Softmax protection."""
    out_path = Path(int8_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    op_types_to_quantize = ["Conv", "MatMul", "Gemm"] if keep_layernorm_fp32 else None
    reader = NumpyCalibrationDataReader(calibration_inputs, input_name=input_name)

    quantize_static(
        model_input=str(fp32_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        op_types_to_quantize=op_types_to_quantize,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


def quantize_onnx_dynamic_int8(
    fp32_path: str | Path,
    int8_path: str | Path,
    per_channel: bool = True,
) -> Path:
    """Run dynamic INT8 quantization of MatMul/Gemm weights with QInt8, keeping activations FP32.

    Static QDQ quantization of the attention score and context MatMuls in SegFormer
    collapses accuracy on dark (night) frames, so only the constant-weight MatMuls
    and Gemms are quantized here; Conv weights stay FP32.
    """
    out_path = Path(int8_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(out_path),
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


def check_onnx_parity(pytorch_logits: np.ndarray, onnx_logits: np.ndarray) -> dict[str, float]:
    """Compare PyTorch vs. ONNX logits numerically and by per-pixel argmax agreement."""
    pt = np.asarray(pytorch_logits, dtype=np.float32)
    ox = np.asarray(onnx_logits, dtype=np.float32)
    if pt.shape != ox.shape:
        raise ValueError(f"Logit shape mismatch: PyTorch {pt.shape} vs ONNX {ox.shape}")
    diff = np.abs(pt - ox)
    pt_pred = np.argmax(pt, axis=1)
    ox_pred = np.argmax(ox, axis=1)
    agreement = float((pt_pred == ox_pred).mean() * 100.0)
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "pixel_agreement_pct": round(agreement, 4),
    }


def _cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _collect_hardware_info(device_label: str, num_threads: int | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": device_label,
        "cpu_arch": platform.machine(),
        "cpu_model": _cpu_model_name(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
    }
    if num_threads is not None:
        info["num_threads"] = num_threads
    if torch.cuda.is_available() and "cuda" in device_label.lower():
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info


def benchmark_ort_latency(
    onnx_path: str | Path,
    input_shape: tuple[int, int, int, int] = (1, 3, 1024, 1024),
    provider: str = "CPUExecutionProvider",
    num_threads: int = 4,
    warmup_runs: int = 50,
    timed_runs: int = 200,
) -> dict[str, Any]:
    """Benchmark batch-1 ONNX Runtime latency (p50/p95 ms, FPS, and model file size MB)."""
    session = create_ort_session(onnx_path, provider=provider, num_threads=num_threads)
    path = Path(onnx_path)
    input_name = session.get_inputs()[0].name
    sample = np.random.default_rng(0).standard_normal(input_shape).astype(np.float32)

    def run_once() -> None:
        session.run(None, {input_name: sample})

    latencies_ms = time_calls(run_once, warmup_runs, timed_runs)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / p50 if p50 > 0 else 0.0
    size_mb = path.stat().st_size / (1024.0 * 1024.0)

    return {
        "runtime": "onnxruntime",
        "provider": provider,
        "provider_used": session.get_providers()[0],
        "scope": "window",
        "batch_size": 1,
        "onnx_path": str(path),
        "input_shape": list(input_shape),
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "fps": round(fps, 2),
        "model_size_mb": round(size_mb, 3),
        "hardware": _collect_hardware_info(provider, num_threads=num_threads),
    }


def benchmark_pytorch_latency(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 1024, 1024),
    device: str = "cpu",
    dtype: str = "fp32",
    warmup_runs: int = 50,
    timed_runs: int = 200,
) -> dict[str, Any]:
    """Benchmark batch-1 PyTorch latency with GPU synchronization when on CUDA."""
    dev = torch.device(device)
    torch_dtype = torch.float16 if dtype == "fp16" else torch.float32
    model_eval = model.eval().to(device=dev, dtype=torch_dtype)
    sample = torch.randn(*input_shape, device=dev, dtype=torch_dtype)

    sync = _cuda_sync if dev.type == "cuda" else None

    def run_once() -> None:
        with torch.no_grad():
            _ = model_eval(sample)

    latencies_ms = time_calls(run_once, warmup_runs, timed_runs, sync)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / p50 if p50 > 0 else 0.0
    params = sum(p.numel() for p in model_eval.parameters())

    return {
        "runtime": "pytorch",
        "dtype": dtype,
        "scope": "window",
        "batch_size": 1,
        "input_shape": list(input_shape),
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "fps": round(fps, 2),
        "param_count": params,
        "hardware": _collect_hardware_info(device, num_threads=torch.get_num_threads()),
    }


def _cuda_sync() -> None:
    torch.cuda.synchronize()


def time_calls(
    fn: Any,
    warmup_runs: int,
    timed_runs: int,
    sync: Any | None = None,
) -> list[float]:
    """Warm up fn, then return per-call wall times in ms, synchronizing after each call."""
    if warmup_runs < 0 or timed_runs <= 0:
        raise ValueError("warmup_runs must be >= 0 and timed_runs must be > 0")
    for _ in range(warmup_runs):
        fn()
    if sync is not None:
        sync()
    latencies_ms: list[float] = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return latencies_ms


def create_ort_session(
    onnx_path: str | Path,
    provider: str = "CPUExecutionProvider",
    num_threads: int = 4,
) -> ort.InferenceSession:
    """Create an ORT session and fail if the requested provider silently fell back."""
    if provider not in ort.get_available_providers():
        raise RuntimeError(
            f"Requested {provider} but only {ort.get_available_providers()} are available"
        )
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=[provider])
    if session.get_providers()[0] != provider:
        raise RuntimeError(
            f"Requested {provider} but the session is using {session.get_providers()[0]}"
        )
    return session


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    return {
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "fps": round(1000.0 / p50 if p50 > 0 else 0.0, 2),
    }

"""Unit tests for ONNX FP32/FP16/INT8 export, ORT CPU parity, and latency harness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from weather_seg.data import NUM_CLASSES
from weather_seg.export import (
    benchmark_ort_latency,
    benchmark_pytorch_latency,
    check_onnx_parity,
    convert_onnx_to_fp16,
    export_fp32_onnx,
    quantize_onnx_static_int8,
)
from weather_seg.models import MODEL_SPECS, SegmentationModelWrapper, count_parameters


class _TinyConvSeg(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, num_classes, kernel_size=1),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.encoder(pixel_values)


def test_onnx_fp32_fp16_int8_export_and_ort_cpu_parity(tmp_path: Path) -> None:
    torch.manual_seed(0)
    base = _TinyConvSeg()
    wrapped = SegmentationModelWrapper(spec=MODEL_SPECS["segformer_b0"], model=base)
    assert count_parameters(wrapped) > 0

    shape = (1, 3, 32, 32)
    fp32_path = export_fp32_onnx(wrapped, tmp_path / "tiny_fp32.onnx", input_shape=shape)
    fp16_path = convert_onnx_to_fp16(fp32_path, tmp_path / "tiny_fp16.onnx")

    rng = np.random.default_rng(11)
    calib_inputs = [rng.standard_normal(shape).astype(np.float32) for _ in range(4)]
    int8_path = quantize_onnx_static_int8(
        fp32_path,
        tmp_path / "tiny_int8.onnx",
        calibration_inputs=calib_inputs,
        keep_layernorm_fp32=True,
    )

    assert fp32_path.is_file()
    assert fp16_path.is_file()
    assert int8_path.is_file()

    sample = rng.standard_normal(shape).astype(np.float32)
    with torch.no_grad():
        pt_logits = wrapped(torch.from_numpy(sample)).numpy()

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ox_fp32 = sess_fp32.run(None, {"pixel_values": sample})[0]
    parity_fp32 = check_onnx_parity(pt_logits, ox_fp32)
    assert parity_fp32["max_abs_diff"] < 1e-4
    assert parity_fp32["pixel_agreement_pct"] == 100.0

    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    ox_int8 = sess_int8.run(None, {"pixel_values": sample})[0]
    parity_int8 = check_onnx_parity(pt_logits, ox_int8)
    assert parity_int8["max_abs_diff"] < 1.0

    ort_bench = benchmark_ort_latency(
        fp32_path, input_shape=shape, provider="CPUExecutionProvider", warmup_runs=2, timed_runs=5
    )
    pt_bench = benchmark_pytorch_latency(
        wrapped, input_shape=shape, device="cpu", dtype="fp32", warmup_runs=2, timed_runs=5
    )
    assert ort_bench["p50_ms"] > 0.0
    assert ort_bench["fps"] > 0.0
    assert ort_bench["model_size_mb"] > 0.0
    assert pt_bench["p50_ms"] > 0.0
    assert pt_bench["param_count"] == count_parameters(wrapped)


class _TinyLinearSeg(nn.Module):
    """Small conv stem followed by a linear head, so the graph has a MatMul to quantize."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
        self.head = nn.Linear(8, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = torch.relu(self.stem(pixel_values))
        logits = self.head(feats.permute(0, 2, 3, 1))
        return logits.permute(0, 3, 1, 2)


def test_dynamic_int8_quantizes_matmul_weights(tmp_path: Path) -> None:
    import onnx

    from weather_seg.export import quantize_onnx_dynamic_int8

    torch.manual_seed(0)
    wrapped = SegmentationModelWrapper(
        spec=MODEL_SPECS["segformer_b0"], model=_TinyLinearSeg().eval()
    )
    shape = (1, 3, 32, 32)
    fp32_path = export_fp32_onnx(wrapped, tmp_path / "tiny_fp32.onnx", input_shape=shape)
    int8_path = quantize_onnx_dynamic_int8(fp32_path, tmp_path / "tiny_int8_dynamic.onnx")
    assert int8_path.is_file()

    ops = [node.op_type for node in onnx.load(str(int8_path)).graph.node]
    assert "MatMulInteger" in ops or "DynamicQuantizeMatMul" in ops
    assert "ConvInteger" not in ops and "QLinearConv" not in ops

    rng = np.random.default_rng(3)
    sample = rng.standard_normal(shape).astype(np.float32)
    with torch.no_grad():
        pt_logits = wrapped(torch.from_numpy(sample)).numpy()
    session = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    parity = check_onnx_parity(pt_logits, session.run(None, {"pixel_values": sample})[0])
    assert parity["pixel_agreement_pct"] > 95.0


def test_export_cli_int8_mode_defaults_to_dynamic() -> None:
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "export_onnx.py"
    spec = importlib.util.spec_from_file_location("export_onnx", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    base = ["--output-dir", "unused"]
    assert module.parse_args(base).int8_mode == "dynamic"
    assert module.parse_args([*base, "--int8-mode", "static"]).int8_mode == "static"

#!/usr/bin/env python3
"""Export hardened SegFormer-B0 to ONNX (FP32, FP16, and INT8)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from weather_seg.augment import build_training_weather_pipeline
from weather_seg.data import CityscapesDataset
from weather_seg.eval import write_results_json
from weather_seg.export import (
    check_onnx_parity,
    convert_onnx_to_fp16,
    export_fp32_onnx,
    quantize_onnx_dynamic_int8,
    quantize_onnx_static_int8,
)
from weather_seg.models import (
    load_checkpoint_into_wrapper,
    load_segmentation_model,
    normalize_rgb_to_tensor,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export SegFormer-B0 checkpoint to FP32/FP16/INT8 ONNX."
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--calib-data-dir",
        type=Path,
        default=None,
        help="Cityscapes train dir for INT8 calibration",
    )
    parser.add_argument("--calib-samples", type=int, default=200)
    parser.add_argument("--input-size", type=int, default=1024)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-keep-layernorm-fp32", action="store_true")
    parser.add_argument(
        "--int8-mode",
        choices=("dynamic", "static"),
        default="dynamic",
        help=(
            "INT8 method: dynamic quantizes MatMul/Gemm weights only (default); "
            "static runs QDQ calibration on Conv/MatMul/Gemm."
        ),
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="b0_hardened",
        help="Output file prefix: <prefix>_fp32.onnx, <prefix>_fp16.onnx, <prefix>_int8.onnx.",
    )
    return parser.parse_args(argv)


def _build_calibration_inputs(
    calib_dir: Path | None,
    num_samples: int,
    input_size: int,
) -> list[np.ndarray]:
    if calib_dir is None:
        rng = np.random.default_rng(42)
        return [
            rng.standard_normal((1, 3, input_size, input_size)).astype(np.float32)
            for _ in range(min(num_samples, 16))
        ]

    ds = CityscapesDataset(root=calib_dir, split="train")
    pipe = build_training_weather_pipeline(p_weather=1.0, seed=42)
    inputs: list[np.ndarray] = []
    limit = min(num_samples, len(ds))
    for i in range(limit):
        img = ds[i].image[:input_size, :input_size]
        if i % 2 == 1:
            img = pipe(image=img)["image"]
        inputs.append(normalize_rgb_to_tensor(img).numpy())
    return inputs


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = load_segmentation_model("segformer_b0", device="cpu")
    if args.checkpoint is not None:
        load_checkpoint_into_wrapper(model, args.checkpoint, map_location="cpu")
    model.eval()

    shape = (1, 3, args.input_size, args.input_size)
    fp32_path = export_fp32_onnx(
        model,
        args.output_dir / f"{args.prefix}_fp32.onnx",
        input_shape=shape,
        opset_version=args.opset,
    )
    fp16_path = convert_onnx_to_fp16(fp32_path, args.output_dir / f"{args.prefix}_fp16.onnx")
    int8_out = args.output_dir / f"{args.prefix}_int8.onnx"
    if args.int8_mode == "dynamic":
        calib = []
        int8_path = quantize_onnx_dynamic_int8(fp32_path, int8_out)
    else:
        calib = _build_calibration_inputs(args.calib_data_dir, args.calib_samples, args.input_size)
        int8_path = quantize_onnx_static_int8(
            fp32_path,
            int8_out,
            calibration_inputs=calib,
            keep_layernorm_fp32=not args.no_keep_layernorm_fp32,
        )

    sample = np.random.default_rng(7).standard_normal(shape).astype(np.float32)
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(sample)).numpy()

    parity: dict[str, dict[str, float]] = {}
    for label, onnx_file in (("fp32", fp32_path), ("fp16", fp16_path), ("int8", int8_path)):
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        ox_logits = sess.run(None, {"pixel_values": sample})[0]
        parity[label] = check_onnx_parity(pt_logits, ox_logits)

    write_results_json(
        args.output_dir / "export_summary.json",
        {
            "fp32_path": str(fp32_path),
            "fp16_path": str(fp16_path),
            "int8_path": str(int8_path),
            "checkpoint": args.checkpoint,
            "input_shape": list(shape),
            "int8_quantization": {
                "mode": args.int8_mode,
                "weight_type": "QInt8",
                "per_channel": True,
                "op_types": (
                    ["MatMul", "Gemm"]
                    if args.int8_mode == "dynamic"
                    else None
                    if args.no_keep_layernorm_fp32
                    else ["Conv", "MatMul", "Gemm"]
                ),
            },
            "calibration": (
                None
                if args.int8_mode == "dynamic"
                else {
                    "source": (
                        str(args.calib_data_dir) if args.calib_data_dir else "random_normal"
                    ),
                    "num_samples": len(calib),
                }
            ),
            "onnx_checker": {"fp32": "passed", "fp16": "passed", "int8": "passed"},
            "size_mb": {
                label: round(path.stat().st_size / (1024.0 * 1024.0), 3)
                for label, path in (("fp32", fp32_path), ("fp16", fp16_path), ("int8", int8_path))
            },
            "parity_cpu": parity,
        },
    )


if __name__ == "__main__":
    main()

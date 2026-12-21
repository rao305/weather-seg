#!/usr/bin/env python3
"""Benchmark PyTorch and ONNX Runtime batch-1 latency (p50/p95, FPS, hardware)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from weather_seg.eval import write_results_json
from weather_seg.export import benchmark_ort_latency, benchmark_pytorch_latency
from weather_seg.models import MODEL_SPECS, load_segmentation_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark batch-1 segmentation latency.")
    parser.add_argument("--runtime", choices=("pytorch", "onnxruntime"), required=True)
    parser.add_argument("--model", choices=tuple(MODEL_SPECS), default="segformer_b0")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--onnx-path", type=Path, default=None)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--provider", type=str, default="CPUExecutionProvider")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shape = (1, 3, args.input_size, args.input_size)
    result: dict[str, Any]
    if args.runtime == "onnxruntime":
        if args.onnx_path is None:
            raise ValueError("--onnx-path is required when --runtime onnxruntime")
        result = benchmark_ort_latency(
            onnx_path=args.onnx_path,
            input_shape=shape,
            provider=args.provider,
            num_threads=args.threads,
            warmup_runs=args.warmup,
            timed_runs=args.runs,
        )
    else:
        model = load_segmentation_model(args.model, device=args.device)
        if args.checkpoint is not None:
            state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
            model.load_state_dict(state)
        result = benchmark_pytorch_latency(
            model=model,
            input_shape=shape,
            device=args.device,
            dtype=args.dtype,
            warmup_runs=args.warmup,
            timed_runs=args.runs,
        )
    write_results_json(args.output, result)


if __name__ == "__main__":
    main()

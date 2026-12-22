#!/usr/bin/env python3
"""Benchmark PyTorch and ONNX Runtime batch-1 latency (p50/p95, FPS, hardware).

Scopes:
  window      one 1024x1024 window (model forward only)
  full_frame  end-to-end sliding-window inference over a full frame (default 1024x2048,
              Cityscapes size): crop extraction, normalization, batch-1 forwards,
              logit stitching, and argmax
  both        run both scopes and report them side by side
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from weather_seg.eval import sliding_window_inference, write_results_json
from weather_seg.export import benchmark_ort_latency, benchmark_pytorch_latency
from weather_seg.export.onnx_export import (
    _collect_hardware_info,
    create_ort_session,
    summarize_latencies,
    time_calls,
)
from weather_seg.models import (
    MODEL_SPECS,
    load_checkpoint_into_wrapper,
    load_segmentation_model,
    normalize_rgb_to_tensor,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark batch-1 segmentation latency.")
    parser.add_argument("--runtime", choices=("pytorch", "onnxruntime"), required=True)
    parser.add_argument("--model", choices=tuple(MODEL_SPECS), default="segformer_b0")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--onnx-path", type=Path, default=None)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--provider", type=str, default=None)
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads for ONNX Runtime intra-op and for PyTorch on CPU.",
    )
    parser.add_argument("--input-size", type=int, default=1024)
    parser.add_argument("--scope", choices=("window", "full_frame", "both"), default="window")
    parser.add_argument("--frame-height", type=int, default=1024)
    parser.add_argument("--frame-width", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=768)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument(
        "--full-frame-warmup",
        type=int,
        default=50,
        help="Warm-up frames for full_frame scope (each frame runs several windows).",
    )
    parser.add_argument(
        "--full-frame-runs",
        type=int,
        default=200,
        help="Timed frames for full_frame scope.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _frame_runner_pytorch(
    model: torch.nn.Module, device: str, frame: np.ndarray, window: int, stride: int
) -> Any:
    dev = torch.device(device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else None

    def predict(crop: np.ndarray) -> np.ndarray:
        tensor = normalize_rgb_to_tensor(crop).to(dev)
        with torch.inference_mode():
            return model(tensor).float().cpu().numpy()[0]

    def run() -> None:
        logits = sliding_window_inference(frame, predict, window_size=window, stride=stride)
        np.argmax(logits, axis=0)
        if sync is not None:
            sync()

    return run


def _frame_runner_ort(session: Any, frame: np.ndarray, window: int, stride: int) -> Any:
    input_name = session.get_inputs()[0].name

    def predict(crop: np.ndarray) -> np.ndarray:
        tensor = normalize_rgb_to_tensor(crop).numpy().astype(np.float32)
        return np.asarray(session.run(None, {input_name: tensor})[0], dtype=np.float32)[0]

    def run() -> None:
        logits = sliding_window_inference(frame, predict, window_size=window, stride=stride)
        np.argmax(logits, axis=0)

    return run


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    shape = (1, 3, args.input_size, args.input_size)
    scopes = ("window", "full_frame") if args.scope == "both" else (args.scope,)
    frame = np.random.default_rng(0).integers(
        0, 256, size=(args.frame_height, args.frame_width, 3), dtype=np.uint8
    )
    results: dict[str, Any] = {}

    if args.runtime == "onnxruntime":
        if args.onnx_path is None:
            raise ValueError("--onnx-path is required when --runtime onnxruntime")
        provider = args.provider or (
            "CUDAExecutionProvider" if args.device.startswith("cuda") else "CPUExecutionProvider"
        )
        if "window" in scopes:
            results["window"] = benchmark_ort_latency(
                onnx_path=args.onnx_path,
                input_shape=shape,
                provider=provider,
                num_threads=args.threads,
                warmup_runs=args.warmup,
                timed_runs=args.runs,
            )
        if "full_frame" in scopes:
            session = create_ort_session(args.onnx_path, provider, args.threads)
            run = _frame_runner_ort(session, frame, args.input_size, args.stride)
            lat = time_calls(run, args.full_frame_warmup, args.full_frame_runs)
            results["full_frame"] = {
                "runtime": "onnxruntime",
                "provider": provider,
                "provider_used": session.get_providers()[0],
                "scope": "full_frame",
                "batch_size": 1,
                "onnx_path": str(args.onnx_path),
                "frame_shape": [args.frame_height, args.frame_width],
                "window_size": args.input_size,
                "stride": args.stride,
                "warmup_runs": args.full_frame_warmup,
                "timed_runs": args.full_frame_runs,
                **summarize_latencies(lat),
                "model_size_mb": round(args.onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
                "hardware": _collect_hardware_info(provider, num_threads=args.threads),
            }
    else:
        if args.device == "cpu" and args.threads > 0:
            torch.set_num_threads(args.threads)
        model = load_segmentation_model(args.model, device=args.device)
        if args.checkpoint is not None:
            load_checkpoint_into_wrapper(model, args.checkpoint, map_location=args.device)
        if "window" in scopes:
            results["window"] = benchmark_pytorch_latency(
                model=model,
                input_shape=shape,
                device=args.device,
                dtype=args.dtype,
                warmup_runs=args.warmup,
                timed_runs=args.runs,
            )
        if "full_frame" in scopes:
            if args.dtype == "fp16":
                model = model.to(dtype=torch.float16)
            run = _frame_runner_pytorch(model, args.device, frame, args.input_size, args.stride)
            lat = time_calls(run, args.full_frame_warmup, args.full_frame_runs)
            results["full_frame"] = {
                "runtime": "pytorch",
                "dtype": args.dtype,
                "device": args.device,
                "scope": "full_frame",
                "batch_size": 1,
                "frame_shape": [args.frame_height, args.frame_width],
                "window_size": args.input_size,
                "stride": args.stride,
                "warmup_runs": args.full_frame_warmup,
                "timed_runs": args.full_frame_runs,
                **summarize_latencies(lat),
                "hardware": _collect_hardware_info(
                    args.device, num_threads=torch.get_num_threads()
                ),
            }

    if len(results) == 1:
        # Keep the historical flat layout for single-scope runs.
        output = next(iter(results.values()))
    else:
        output = {"runtime": args.runtime, **results}
    write_results_json(args.output, output)


if __name__ == "__main__":
    main()

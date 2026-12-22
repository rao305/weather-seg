#!/usr/bin/env python3
"""Unified 1024x1024 evaluation CLI for Cityscapes, synthetic sweep, BDD100K, and optional ACDC."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from weather_seg.augment import SWEEP_CONDITIONS
from weather_seg.augment.sweep_cache import (
    check_or_write_cache_meta,
    load_or_generate_sweep_image,
)
from weather_seg.data import (
    ACDCDataset,
    BDD100KDataset,
    CityscapesDataset,
    build_luminance_slices,
    compute_mean_luminance,
)
from weather_seg.eval import (
    ConfusionMatrixMetrics,
    sliding_window_inference,
    write_results_json,
)
from weather_seg.models import (
    MODEL_SPECS,
    count_parameters,
    load_checkpoint_into_wrapper,
    load_segmentation_model,
    normalize_rgb_to_tensor,
)

SWEEP_SEVERITIES: tuple[str, ...] = ("mild", "moderate", "severe")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate segmentation models under frozen 1024x1024 protocol."
    )
    parser.add_argument("--model", required=True, choices=tuple(MODEL_SPECS))
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional local fine-tuned checkpoint (.pt), e.g. A2/A3/A4 best.pt",
    )
    parser.add_argument(
        "--dataset", required=True, choices=("cityscapes", "cityscapes_sweep", "bdd100k", "acdc")
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument(
        "--acdc-dir", type=Path, default=None, help="Optional ACDC root when --dataset acdc"
    )
    parser.add_argument("--window-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=768)
    parser.add_argument("--small-frame-policy", choices=("pad", "resize_short_side"), default="pad")
    parser.add_argument(
        "--window-batch-size",
        type=int,
        default=4,
        help="Sliding windows per forward pass; halved automatically on CUDA out-of-memory.",
    )
    parser.add_argument(
        "--amp",
        choices=("auto", "bf16", "fp16", "none"),
        default="auto",
        help="Autocast dtype. auto = bf16 on CUDA with bf16 support, fp16 on other CUDA, none on CPU.",
    )
    parser.add_argument("--sweep-seed", type=int, default=2026)
    parser.add_argument(
        "--sweep-conditions",
        nargs="+",
        choices=SWEEP_CONDITIONS,
        default=None,
        help="Subset of sweep conditions to score (default: all five).",
    )
    parser.add_argument(
        "--sweep-severities",
        nargs="+",
        choices=SWEEP_SEVERITIES,
        default=None,
        help="Subset of sweep severities to score (default: mild, moderate, severe).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Evaluate a deterministic evenly strided subset of this many images.",
    )
    parser.add_argument(
        "--sweep-max-images",
        type=int,
        default=None,
        help="Like --max-samples, applied to cityscapes_sweep (default: all images).",
    )
    parser.add_argument(
        "--subset-indices",
        type=Path,
        default=None,
        help="JSON file with an explicit list of dataset indices to evaluate.",
    )
    parser.add_argument(
        "--luminance-slices",
        type=Path,
        default=None,
        help="Frozen bdd100k_luminance_slices.json; recomputed from images when omitted.",
    )
    parser.add_argument(
        "--sweep-cache-dir",
        type=Path,
        default=None,
        help=(
            "Directory of cached sweep PNGs (<dir>/<condition>_s<level>/<idx:05d>.png). "
            "Cached images are loaded as-is; missing ones are generated and saved losslessly."
        ),
    )
    parser.add_argument(
        "--onnx-path",
        type=Path,
        default=None,
        help="Score an exported ONNX model (FP32/FP16/INT8) with ONNX Runtime instead of PyTorch.",
    )
    parser.add_argument(
        "--onnx-provider",
        type=str,
        default=None,
        help=(
            "ONNX Runtime provider (default: CUDAExecutionProvider when --device is cuda "
            "and it is available, else CPUExecutionProvider)."
        ),
    )
    parser.add_argument(
        "--onnx-threads",
        type=int,
        default=0,
        help="ONNX Runtime intra-op threads (0 = runtime default).",
    )
    parser.add_argument(
        "--prefetch",
        type=int,
        default=2,
        help="Number of upcoming images decoded (and corrupted) on a background thread.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Exit successfully without evaluating when --output already exists.",
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def resolve_amp_dtype(amp: str, device: str) -> torch.dtype | None:
    """Map the --amp choice to an autocast dtype (None means full precision)."""
    on_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if amp == "none" or not on_cuda:
        return None
    if amp == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if amp == "bf16":
        return torch.bfloat16
    if amp == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported amp mode: {amp}")


def amp_name(dtype: torch.dtype | None) -> str:
    if dtype is torch.bfloat16:
        return "bf16"
    if dtype is torch.float16:
        return "fp16"
    return "none"


def select_subset_indices(
    num_samples: int,
    max_samples: int | None = None,
    subset_indices: list[int] | None = None,
) -> list[int]:
    """Return dataset indices to evaluate: explicit list, evenly strided subset, or all."""
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if subset_indices is not None:
        chosen = [int(i) for i in subset_indices]
        if not chosen:
            raise ValueError("subset_indices must not be empty")
        bad = [i for i in chosen if i < 0 or i >= num_samples]
        if bad:
            raise ValueError(f"subset_indices out of range [0, {num_samples}): {bad[:5]}")
        return chosen
    if max_samples is None or max_samples >= num_samples:
        return list(range(num_samples))
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    positions = np.linspace(0, num_samples - 1, num=max_samples)
    return sorted({int(round(p)) for p in positions})


def load_subset_indices(path: Path | None) -> list[int] | None:
    if path is None:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data["indices"]
    return [int(i) for i in data]


class WindowPredictor:
    """Batched sliding-window predictor with AMP and CUDA OOM fallback."""

    def __init__(
        self,
        wrapper: torch.nn.Module,
        device: str,
        amp_dtype: torch.dtype | None,
        window_batch_size: int,
    ) -> None:
        if window_batch_size <= 0:
            raise ValueError(f"window_batch_size must be positive, got {window_batch_size}")
        self.wrapper = wrapper
        self.device = device
        self.amp_dtype = amp_dtype
        self.window_batch_size = window_batch_size
        self.device_type = "cuda" if device.startswith("cuda") else "cpu"

    def _forward(self, crops: list[np.ndarray]) -> np.ndarray:
        batch = torch.cat([normalize_rgb_to_tensor(c) for c in crops], dim=0).to(self.device)
        with (
            torch.inference_mode(),
            torch.amp.autocast(
                device_type=self.device_type,
                dtype=self.amp_dtype or torch.float32,
                enabled=self.amp_dtype is not None,
            ),
        ):
            logits = self.wrapper.predict_logits(batch)
        return logits.float().cpu().numpy()

    def predict_single(self, crop: np.ndarray) -> np.ndarray:
        return self._forward([crop])[0]

    def predict_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        outputs: list[np.ndarray] = []
        start = 0
        while start < len(crops):
            chunk = crops[start : start + self.window_batch_size]
            try:
                outputs.append(self._forward(chunk))
            except torch.cuda.OutOfMemoryError:
                if len(chunk) == 1:
                    raise
                torch.cuda.empty_cache()
                self.window_batch_size = max(1, len(chunk) // 2)
                print(f"CUDA out of memory; reducing window batch size to {self.window_batch_size}")
                continue
            start += len(chunk)
        return np.concatenate(outputs, axis=0)


class OnnxWindowPredictor:
    """Sliding-window predictor backed by an ONNX Runtime session (batch-1 export)."""

    def __init__(self, onnx_path: Path, provider: str, num_threads: int = 0) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        if num_threads > 0:
            options.intra_op_num_threads = num_threads
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=options, providers=[provider]
        )
        self.provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.window_batch_size = 1

    def _run(self, crop: np.ndarray) -> np.ndarray:
        tensor = normalize_rgb_to_tensor(crop).numpy().astype(np.float32)
        logits = self.session.run(None, {self.input_name: tensor})[0]
        return np.asarray(logits, dtype=np.float32)

    def predict_single(self, crop: np.ndarray) -> np.ndarray:
        return self._run(crop)[0]

    def predict_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([self._run(crop) for crop in crops], axis=0)


def resolve_onnx_provider(requested: str | None, device: str) -> str:
    if requested:
        return requested
    if device.startswith("cuda"):
        import onnxruntime as ort

        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "CUDAExecutionProvider"
    return "CPUExecutionProvider"


def prefetch_samples(
    loaders: list[Any],
    depth: int,
) -> Iterator[Any]:
    """Yield loader() results in order, computing up to depth of them ahead on a thread."""
    if depth <= 0 or len(loaders) <= 1:
        for loader in loaders:
            yield loader()
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = [pool.submit(loader) for loader in loaders[:depth]]
        next_submit = len(pending)
        for i in range(len(loaders)):
            future = pending.pop(0)
            if next_submit < len(loaders):
                pending.append(pool.submit(loaders[next_submit]))
                next_submit += 1
            yield future.result()
            del future, i


def _load_image_and_mask(ds: Any, idx: int) -> tuple[Any, np.ndarray, np.ndarray]:
    sample = ds[idx]
    return sample, sample.image, sample.mask


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.skip_existing and args.output.is_file():
        print(f"Skipping {args.output}: output already exists")
        return

    start_time = time.perf_counter()
    runtime_info: dict[str, Any]
    if args.onnx_path is not None:
        if args.checkpoint is not None:
            raise ValueError("--checkpoint cannot be combined with --onnx-path")
        provider = resolve_onnx_provider(args.onnx_provider, args.device)
        predictor: Any = OnnxWindowPredictor(args.onnx_path, provider, args.onnx_threads)
        amp_dtype = None
        runtime_info = {
            "runtime": "onnxruntime",
            "onnx_path": str(args.onnx_path),
            "provider": predictor.provider,
        }
    else:
        wrapper = load_segmentation_model(args.model, device=args.device)
        if args.checkpoint is not None:
            load_checkpoint_into_wrapper(wrapper, args.checkpoint, map_location=args.device)
        wrapper.eval()
        amp_dtype = resolve_amp_dtype(args.amp, args.device)
        predictor = WindowPredictor(wrapper, args.device, amp_dtype, args.window_batch_size)
        runtime_info = {"runtime": "pytorch"}
    explicit_indices = load_subset_indices(args.subset_indices)

    def infer(image: np.ndarray) -> np.ndarray:
        return sliding_window_inference(
            image,
            predictor.predict_single,
            window_size=args.window_size,
            stride=args.stride,
            small_frame_policy=args.small_frame_policy,
            predict_batch_logits=predictor.predict_batch,
            window_batch_size=predictor.window_batch_size,
        )

    report: dict[str, Any] = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "param_count": None if args.onnx_path is not None else count_parameters(wrapper),
        "dataset": args.dataset,
        "window_size": args.window_size,
        "stride": args.stride,
        "small_frame_policy": args.small_frame_policy,
    }

    def record_subset(indices: list[int], total: int) -> None:
        report["num_evaluated"] = len(indices)
        report["num_total"] = total
        if len(indices) != total:
            report["subset_indices"] = indices

    if args.dataset == "cityscapes":
        ds = CityscapesDataset(root=args.data_dir, split=args.split)
        indices = select_subset_indices(len(ds), args.max_samples, explicit_indices)
        record_subset(indices, len(ds))
        metrics = ConfusionMatrixMetrics()
        for _sample, image, mask in prefetch_samples(
            [lambda i=i: _load_image_and_mask(ds, i) for i in indices], args.prefetch
        ):
            logits = infer(image)
            metrics.update(np.argmax(logits, axis=0), mask)
        report["metrics"] = metrics.compute()

    elif args.dataset == "cityscapes_sweep":
        ds = CityscapesDataset(root=args.data_dir, split=args.split)
        max_images = (
            args.sweep_max_images if args.sweep_max_images is not None else args.max_samples
        )
        indices = select_subset_indices(len(ds), max_images, explicit_indices)
        record_subset(indices, len(ds))
        conditions = args.sweep_conditions or list(SWEEP_CONDITIONS)
        severities = args.sweep_severities or list(SWEEP_SEVERITIES)
        report["sweep_seed"] = args.sweep_seed
        if args.sweep_cache_dir is not None:
            check_or_write_cache_meta(
                args.sweep_cache_dir,
                {"sweep_seed": args.sweep_seed, "split": args.split, "num_total": len(ds)},
            )
            report["sweep_cache_dir"] = str(args.sweep_cache_dir)
        sweep_results: dict[str, dict[str, Any]] = {}
        all_mious: list[float] = []
        for cond in conditions:
            sweep_results[cond] = {}
            for sev in severities:
                metrics = ConfusionMatrixMetrics()

                def load_corrupted(i: int, cond: str = cond, sev: str = sev) -> tuple[Any, ...]:
                    sample = ds[i]
                    corrupted = load_or_generate_sweep_image(
                        sample.image,
                        condition=cond,
                        severity=sev,
                        seed=args.sweep_seed + i,
                        sample_idx=i,
                        cache_dir=args.sweep_cache_dir,
                    )
                    return sample, corrupted, sample.mask

                for _sample, corrupted, mask in prefetch_samples(
                    [lambda i=i: load_corrupted(i) for i in indices], args.prefetch
                ):
                    logits = infer(corrupted)
                    metrics.update(np.argmax(logits, axis=0), mask)
                res = metrics.compute()
                sweep_results[cond][sev] = res
                all_mious.append(res["miou"])
        report["sweep"] = sweep_results
        report["mean_sweep_miou"] = round(float(np.mean(all_mious)), 4)

    elif args.dataset == "bdd100k":
        ds = BDD100KDataset(root=args.data_dir, split=args.split)
        indices = select_subset_indices(len(ds), args.max_samples, explicit_indices)
        record_subset(indices, len(ds))
        if args.luminance_slices is not None:
            frozen = json.loads(args.luminance_slices.read_text(encoding="utf-8"))
            slices: dict[str, Any] = {
                "slice_by_id": frozen["slice_by_id"],
                "threshold_luminance": frozen["threshold_luminance"],
            }
            report["luminance_slices_source"] = str(args.luminance_slices)
        else:
            luma_map = {ds[i].image_id: compute_mean_luminance(ds[i].image) for i in range(len(ds))}
            slices = build_luminance_slices(luma_map, low_light_fraction=0.20)
            report["luminance_slices_source"] = "recomputed"
        overall = ConfusionMatrixMetrics()
        low_light = ConfusionMatrixMetrics()
        daytime = ConfusionMatrixMetrics()
        for sample, image, _mask in prefetch_samples(
            [lambda i=i: _load_image_and_mask(ds, i) for i in indices], args.prefetch
        ):
            logits = infer(image)
            pred = np.argmax(logits, axis=0)
            overall.update(pred, sample.mask)
            if slices["slice_by_id"][sample.image_id] == "low_light":
                low_light.update(pred, sample.mask)
            else:
                daytime.update(pred, sample.mask)
        report["luminance_threshold"] = slices["threshold_luminance"]
        report["metrics"] = {
            "overall": overall.compute(),
            "low_light": low_light.compute(),
            "daytime": daytime.compute(),
        }

    elif args.dataset == "acdc":
        acdc_root = args.acdc_dir or args.data_dir
        ds = ACDCDataset(acdc_dir=acdc_root, split=args.split)
        indices = select_subset_indices(len(ds), args.max_samples, explicit_indices)
        record_subset(indices, len(ds))
        overall = ConfusionMatrixMetrics()
        by_cond: dict[str, ConfusionMatrixMetrics] = {}
        for idx in indices:
            sample = ds[idx]
            cond = str(sample.meta["condition"])
            by_cond.setdefault(cond, ConfusionMatrixMetrics())
            logits = infer(sample.image)
            pred = np.argmax(logits, axis=0)
            overall.update(pred, sample.mask)
            by_cond[cond].update(pred, sample.mask)
        report["metrics"] = {
            "overall": overall.compute(),
            "per_condition": {k: v.compute() for k, v in sorted(by_cond.items())},
        }

    report["inference"] = {
        **runtime_info,
        "amp": amp_name(amp_dtype),
        "window_batch_size": 1 if args.onnx_path is not None else args.window_batch_size,
        "final_window_batch_size": predictor.window_batch_size,
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }
    write_results_json(args.output, report)


if __name__ == "__main__":
    main()

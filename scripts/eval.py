#!/usr/bin/env python3
"""Unified 1024x1024 evaluation CLI for Cityscapes, synthetic sweep, BDD100K, and optional ACDC."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from weather_seg.augment import SWEEP_CONDITIONS, apply_severity_corruption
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
    load_segmentation_model,
    normalize_rgb_to_tensor,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate segmentation models under frozen 1024x1024 protocol."
    )
    parser.add_argument("--model", required=True, choices=tuple(MODEL_SPECS))
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Optional local state_dict checkpoint (.pt)"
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
    parser.add_argument("--sweep-seed", type=int, default=2026)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wrapper = load_segmentation_model(args.model, device=args.device)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        wrapper.load_state_dict(state)
    wrapper.eval()

    def predict_window(crop_rgb: np.ndarray) -> np.ndarray:
        tensor = normalize_rgb_to_tensor(crop_rgb).to(args.device)
        with torch.no_grad():
            logits = wrapper.predict_logits(tensor)
        return logits[0].detach().cpu().numpy()

    report: dict[str, Any] = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "param_count": count_parameters(wrapper),
        "dataset": args.dataset,
        "window_size": args.window_size,
        "stride": args.stride,
        "small_frame_policy": args.small_frame_policy,
    }

    if args.dataset == "cityscapes":
        ds = CityscapesDataset(root=args.data_dir, split=args.split)
        metrics = ConfusionMatrixMetrics()
        for idx in range(len(ds)):
            sample = ds[idx]
            logits = sliding_window_inference(
                sample.image,
                predict_window,
                window_size=args.window_size,
                stride=args.stride,
                small_frame_policy=args.small_frame_policy,
            )
            metrics.update(np.argmax(logits, axis=0), sample.mask)
        report["metrics"] = metrics.compute()

    elif args.dataset == "cityscapes_sweep":
        ds = CityscapesDataset(root=args.data_dir, split=args.split)
        sweep_results: dict[str, dict[str, Any]] = {}
        all_mious: list[float] = []
        for cond in SWEEP_CONDITIONS:
            sweep_results[cond] = {}
            for sev in ("mild", "moderate", "severe"):
                metrics = ConfusionMatrixMetrics()
                for idx in range(len(ds)):
                    sample = ds[idx]
                    corrupted = apply_severity_corruption(
                        sample.image, condition=cond, severity=sev, seed=args.sweep_seed + idx
                    )
                    logits = sliding_window_inference(
                        corrupted,
                        predict_window,
                        window_size=args.window_size,
                        stride=args.stride,
                        small_frame_policy=args.small_frame_policy,
                    )
                    metrics.update(np.argmax(logits, axis=0), sample.mask)
                res = metrics.compute()
                sweep_results[cond][sev] = res
                all_mious.append(res["miou"])
        report["sweep"] = sweep_results
        report["mean_sweep_miou"] = round(float(np.mean(all_mious)), 4)

    elif args.dataset == "bdd100k":
        ds = BDD100KDataset(root=args.data_dir, split=args.split)
        luma_map = {ds[i].image_id: compute_mean_luminance(ds[i].image) for i in range(len(ds))}
        slices = build_luminance_slices(luma_map, low_light_fraction=0.20)
        overall = ConfusionMatrixMetrics()
        low_light = ConfusionMatrixMetrics()
        daytime = ConfusionMatrixMetrics()
        for idx in range(len(ds)):
            sample = ds[idx]
            logits = sliding_window_inference(
                sample.image,
                predict_window,
                window_size=args.window_size,
                stride=args.stride,
                small_frame_policy=args.small_frame_policy,
            )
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
        overall = ConfusionMatrixMetrics()
        by_cond: dict[str, ConfusionMatrixMetrics] = {}
        for idx in range(len(ds)):
            sample = ds[idx]
            cond = str(sample.meta["condition"])
            by_cond.setdefault(cond, ConfusionMatrixMetrics())
            logits = sliding_window_inference(
                sample.image,
                predict_window,
                window_size=args.window_size,
                stride=args.stride,
                small_frame_policy=args.small_frame_policy,
            )
            pred = np.argmax(logits, axis=0)
            overall.update(pred, sample.mask)
            by_cond[cond].update(pred, sample.mask)
        report["metrics"] = {
            "overall": overall.compute(),
            "per_condition": {k: v.compute() for k, v in sorted(by_cond.items())},
        }

    write_results_json(args.output, report)


if __name__ == "__main__":
    main()

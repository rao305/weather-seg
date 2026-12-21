#!/usr/bin/env python3
"""Train SegFormer-B0 ablations (A2 no_aug, A3 weather_aug, A4 weather_aug_distill)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from weather_seg.augment import (
    SWEEP_CONDITIONS,
    apply_severity_corruption,
    build_training_weather_pipeline,
)
from weather_seg.data import CityscapesDataset, split_train_dev_indices
from weather_seg.eval import ConfusionMatrixMetrics, sliding_window_inference
from weather_seg.models import load_segmentation_model, normalize_rgb_to_tensor
from weather_seg.train import TrainConfig, seed_everything, train_b0_ablation

DEV_SWEEP_SEVERITIES: tuple[str, ...] = ("mild", "moderate", "severe")


class CropTrainDataset(Dataset[dict[str, torch.Tensor]]):
    """Random 1024 crop + horizontal flip, then optional photometric weather on the student view.

    The crop and flip are applied once and shared, so clean_images (teacher input) and
    student_images (student input) always show the same spatial region and orientation.
    Weather transforms are applied only to the student view and never move pixels.
    Each (epoch, index) pair draws from its own seeded generator, so results do not
    depend on DataLoader worker count or scheduling.
    """

    def __init__(
        self,
        base: CityscapesDataset,
        crop_size: int,
        use_weather_aug: bool,
        seed: int,
        weather_pipeline: Callable[..., Any] | None = None,
    ) -> None:
        self.base = base
        self.crop_size = crop_size
        self.use_weather_aug = use_weather_aug
        self.seed = seed
        self.epoch = 0
        if weather_pipeline is not None:
            self.weather_pipe = weather_pipeline
        else:
            self.weather_pipe = (
                build_training_weather_pipeline(p_weather=0.8) if use_weather_aug else None
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base)

    def geometry(self, idx: int, height: int, width: int) -> tuple[int, int, int, bool]:
        """Return (y0, x0, crop_size, flipped) for a sample in the current epoch."""
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        cs = min(self.crop_size, height, width)
        y0 = int(rng.integers(0, height - cs + 1)) if height > cs else 0
        x0 = int(rng.integers(0, width - cs + 1)) if width > cs else 0
        flipped = bool(rng.random() < 0.5)
        return y0, x0, cs, flipped

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.base[idx]
        img, mask = sample.image, sample.mask
        h, w = img.shape[:2]
        y0, x0, cs, flipped = self.geometry(idx, h, w)
        clean_crop = img[y0 : y0 + cs, x0 : x0 + cs]
        mask_crop = mask[y0 : y0 + cs, x0 : x0 + cs]

        if flipped:
            clean_crop = np.ascontiguousarray(clean_crop[:, ::-1])
            mask_crop = np.ascontiguousarray(mask_crop[:, ::-1])

        if self.weather_pipe is not None:
            student_crop = self.weather_pipe(image=clean_crop)["image"]
        else:
            student_crop = clean_crop

        return {
            "clean_images": normalize_rgb_to_tensor(clean_crop)[0],
            "student_images": normalize_rgb_to_tensor(student_crop)[0],
            "masks": torch.from_numpy(mask_crop.astype(np.int64)),
        }


def build_synthetic_weather_dev(
    base: CityscapesDataset, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Apply one fixed seeded sweep corruption per dev image (condition and severity cycle)."""
    items: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(len(base)):
        sample = base[i]
        cond = SWEEP_CONDITIONS[i % len(SWEEP_CONDITIONS)]
        sev = DEV_SWEEP_SEVERITIES[(i // len(SWEEP_CONDITIONS)) % len(DEV_SWEEP_SEVERITIES)]
        corrupted = apply_severity_corruption(
            sample.image, condition=cond, severity=sev, seed=seed + i
        )
        items.append((corrupted, sample.mask))
    return items


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SegFormer-B0 ablations.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--ablation", choices=("no_aug", "weather_aug", "weather_aug_distill"), required=True
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--alpha-distill", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--crop-size", type=int, default=1024)
    parser.add_argument("--dev-size", type=int, default=300)
    parser.add_argument(
        "--dev-eval-every",
        type=int,
        default=2,
        help="Run synthetic-weather dev evaluation every N epochs (and on the last epoch).",
    )
    parser.add_argument(
        "--dev-max-images",
        type=int,
        default=None,
        help="Limit dev evaluation to the first N dev images (default: all 300).",
    )
    parser.add_argument("--dev-seed", type=int, default=123)
    parser.add_argument(
        "--no-dev-eval",
        action="store_true",
        help="Skip dev evaluation; best.pt then holds the final-epoch weights.",
    )
    parser.add_argument("--lr-schedule", choices=("poly", "cosine"), default="poly")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--window-batch-size", type=int, default=4)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from trainer_state.pt in --output-dir if it exists.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Exit successfully if train_metrics.json and best.pt already exist in --output-dir.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    if (
        args.skip_existing
        and (out_dir / "train_metrics.json").is_file()
        and (out_dir / "best.pt").is_file()
    ):
        print(f"Skipping training: {out_dir} already has train_metrics.json and best.pt")
        return

    seed_everything(args.seed)
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    full_train = CityscapesDataset(root=args.data_dir, split="train")
    train_idx, dev_idx = split_train_dev_indices(
        len(full_train), dev_size=args.dev_size, seed=args.seed
    )
    train_subset = CityscapesDataset(root=args.data_dir, split="train", indices=train_idx)

    use_weather = args.ablation in {"weather_aug", "weather_aug_distill"}
    ds = CropTrainDataset(
        train_subset, crop_size=args.crop_size, use_weather_aug=use_weather, seed=args.seed
    )
    loader: DataLoader[dict[str, Any]] = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(args.device.startswith("cuda")),
        drop_last=True,
    )

    student = load_segmentation_model("segformer_b0", device=args.device)
    teacher = (
        load_segmentation_model("segformer_b5", device=args.device)
        if args.ablation == "weather_aug_distill"
        else None
    )

    eval_fn = None
    if not args.no_dev_eval and dev_idx:
        if args.dev_max_images is not None:
            dev_idx = dev_idx[: args.dev_max_images]
        dev_base = CityscapesDataset(root=args.data_dir, split="train", indices=dev_idx)
        dev_items = build_synthetic_weather_dev(dev_base, seed=args.dev_seed)
        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.amp_dtype)
        use_amp = amp_dtype is not None and args.device.startswith("cuda")
        device_type = "cuda" if args.device.startswith("cuda") else "cpu"

        def eval_fn(model: torch.nn.Module) -> dict[str, Any]:
            metrics = ConfusionMatrixMetrics()

            def predict_batch(crops: list[np.ndarray]) -> np.ndarray:
                batch = torch.cat([normalize_rgb_to_tensor(c) for c in crops], dim=0).to(
                    args.device
                )
                with (
                    torch.inference_mode(),
                    torch.amp.autocast(
                        device_type=device_type,
                        dtype=amp_dtype or torch.float32,
                        enabled=use_amp,
                    ),
                ):
                    logits = model.predict_logits(batch)
                return logits.float().cpu().numpy()

            for image, mask in dev_items:
                logits = sliding_window_inference(
                    image,
                    lambda crop: predict_batch([crop])[0],
                    predict_batch_logits=predict_batch,
                    window_batch_size=args.window_batch_size,
                )
                metrics.update(np.argmax(logits, axis=0), mask)
            result = metrics.compute()
            return {"miou": result["miou"], "road_iou": result["road_iou"]}

    cfg = TrainConfig(
        ablation=args.ablation,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        alpha_distill=args.alpha_distill,
        temperature=args.temperature,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
        output_dir=args.output_dir,
        crop_size=args.crop_size,
        lr_schedule=args.lr_schedule,
        warmup_ratio=args.warmup_ratio,
        dev_eval_every=args.dev_eval_every,
    )
    train_b0_ablation(
        student=student,
        train_loader=loader,
        config=cfg,
        teacher=teacher,
        eval_fn=eval_fn,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

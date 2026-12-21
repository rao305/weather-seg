#!/usr/bin/env python3
"""Train SegFormer-B0 ablations (A2 no_aug, A3 weather_aug, A4 weather_aug_distill)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from weather_seg.augment import build_training_weather_pipeline
from weather_seg.data import CityscapesDataset, split_train_dev_indices
from weather_seg.models import load_segmentation_model, normalize_rgb_to_tensor
from weather_seg.train import TrainConfig, seed_everything, train_b0_ablation


class _CropTrainDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        base: CityscapesDataset,
        crop_size: int,
        use_weather_aug: bool,
        seed: int,
    ) -> None:
        self.base = base
        self.crop_size = crop_size
        self.use_weather_aug = use_weather_aug
        self.rng = np.random.default_rng(seed)
        self.weather_pipe = (
            build_training_weather_pipeline(p_weather=0.8) if use_weather_aug else None
        )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.base[idx]
        img, mask = sample.image, sample.mask
        h, w = img.shape[:2]
        cs = min(self.crop_size, h, w)
        y0 = int(self.rng.integers(0, h - cs + 1)) if h > cs else 0
        x0 = int(self.rng.integers(0, w - cs + 1)) if w > cs else 0
        clean_crop = img[y0 : y0 + cs, x0 : x0 + cs]
        mask_crop = mask[y0 : y0 + cs, x0 : x0 + cs]

        if self.rng.random() < 0.5:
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


def parse_args() -> argparse.Namespace:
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    full_train = CityscapesDataset(root=args.data_dir, split="train")
    train_idx, _dev_idx = split_train_dev_indices(
        len(full_train), dev_size=args.dev_size, seed=args.seed
    )
    train_subset = CityscapesDataset(root=args.data_dir, split="train", indices=train_idx)

    use_weather = args.ablation in {"weather_aug", "weather_aug_distill"}
    ds = _CropTrainDataset(
        train_subset, crop_size=args.crop_size, use_weather_aug=use_weather, seed=args.seed
    )
    loader: DataLoader[dict[str, Any]] = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=(args.device.startswith("cuda")),
        drop_last=True,
    )

    student = load_segmentation_model("segformer_b0", device=args.device)
    teacher = (
        load_segmentation_model("segformer_b5", device=args.device)
        if args.ablation == "weather_aug_distill"
        else None
    )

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
    )
    train_b0_ablation(
        student=student, train_loader=loader, config=cfg, teacher=teacher, device=args.device
    )


if __name__ == "__main__":
    main()

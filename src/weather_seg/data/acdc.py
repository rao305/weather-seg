"""Optional ACDC adverse-weather dataset hook (zero dependency in v1)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from weather_seg.data.cityscapes import SegmentationSample, validate_train_ids

ACDC_CONDITIONS: tuple[str, ...] = ("fog", "night", "rain", "snow")


class ACDCDataset:
    """Optional loader for local ACDC val directories (--acdc-dir)."""

    def __init__(
        self,
        acdc_dir: str | Path,
        split: str = "val",
        conditions: tuple[str, ...] = ACDC_CONDITIONS,
        transform: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self.root = Path(acdc_dir)
        self.split = split
        self.transform = transform
        self._items: list[tuple[str, str, Path, Path]] = []

        rgb_root = self.root / "rgb_anon"
        gt_root = self.root / "gt"
        if not rgb_root.is_dir() or not gt_root.is_dir():
            raise FileNotFoundError(
                f"Expected ACDC rgb_anon/ and gt/ directories under {self.root}"
            )

        for cond in conditions:
            cond_rgb = rgb_root / cond / split
            cond_gt = gt_root / cond / split
            if not cond_rgb.is_dir() or not cond_gt.is_dir():
                continue
            for img_path in sorted(cond_rgb.rglob("*_rgb_anon.png")):
                rel = img_path.relative_to(cond_rgb)
                mask_name = img_path.name.replace("_rgb_anon.png", "_gt_labelTrainIds.png")
                mask_path = cond_gt / rel.parent / mask_name
                if mask_path.is_file():
                    image_id = img_path.name.replace("_rgb_anon.png", "")
                    self._items.append((image_id, cond, img_path, mask_path))

        if not self._items:
            raise FileNotFoundError(
                f"No ACDC {split} image/mask pairs found under {self.root}"
            )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> SegmentationSample:
        image_id, condition, img_path, mask_path = self._items[idx]
        with Image.open(img_path) as im:
            image = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as mk:
            mask = np.asarray(mk, dtype=np.uint8)
        validate_train_ids(mask, source=image_id)

        if self.transform is not None:
            image, mask = self.transform(image, mask)
            validate_train_ids(mask, source=f"{image_id} (transformed)")

        h, w = image.shape[:2]
        return SegmentationSample(
            image_id=image_id,
            image=image,
            mask=mask,
            meta={
                "dataset": "acdc",
                "split": self.split,
                "condition": condition,
                "height": h,
                "width": w,
                "is_portrait": h > w,
            },
        )

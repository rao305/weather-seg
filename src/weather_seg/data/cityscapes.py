"""Cityscapes dataset loader and official labelId -> trainId mapping."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

NUM_CLASSES = 19
IGNORE_INDEX = 255
ROAD_CLASS_ID = 0
SIDEWALK_CLASS_ID = 1

CITYSCAPES_CLASSES: tuple[str, ...] = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)

# Official Cityscapes labelId (0..33) -> trainId (0..18, 255 ignore) mapping.
_LABEL_ID_TO_TRAIN_ID: dict[int, int] = {
    7: 0,  # road
    8: 1,  # sidewalk
    11: 2,  # building
    12: 3,  # wall
    13: 4,  # fence
    17: 5,  # pole
    19: 6,  # traffic light
    20: 7,  # traffic sign
    21: 8,  # vegetation
    22: 9,  # terrain
    23: 10,  # sky
    24: 11,  # person
    25: 12,  # rider
    26: 13,  # car
    27: 14,  # truck
    28: 15,  # bus
    31: 16,  # train
    32: 17,  # motorcycle
    33: 18,  # bicycle
}


def _build_lut() -> np.ndarray:
    lut = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    for label_id, train_id in _LABEL_ID_TO_TRAIN_ID.items():
        lut[label_id] = train_id
    return lut


LABEL_ID_TO_TRAIN_ID_LUT: np.ndarray = _build_lut()
VALID_TRAIN_IDS: frozenset[int] = frozenset((*range(NUM_CLASSES), IGNORE_INDEX))


def validate_train_ids(mask: np.ndarray, source: str = "") -> None:
    """Enforce Gate G1: mask must be 2D and contain only trainIds in {0..18, 255}."""
    if mask.ndim != 2:
        prefix = f"{source}: " if source else ""
        raise ValueError(f"{prefix}expected 2D trainId mask, got shape {mask.shape}")
    unique_vals = set(np.unique(mask).tolist())
    invalid = unique_vals - VALID_TRAIN_IDS
    if invalid:
        prefix = f"{source}: " if source else ""
        raise ValueError(
            f"{prefix}invalid trainId values {sorted(invalid)}; allowed values are 0..18 and 255"
        )


def map_label_ids_to_train_ids(mask: np.ndarray, source: str = "") -> np.ndarray:
    """Convert a Cityscapes labelId mask (2D or equal-channel RGB) to trainIds."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        if arr.shape[2] < 3:
            raise ValueError(f"{source}: unexpected 3D mask shape {arr.shape}")
        if not (
            np.array_equal(arr[:, :, 0], arr[:, :, 1])
            and np.array_equal(arr[:, :, 0], arr[:, :, 2])
        ):
            raise ValueError(
                f"{source}: RGB mask channels are not identical; cannot decode as Cityscapes labelIds"
            )
        arr = arr[:, :, 0]
    elif arr.ndim != 2:
        raise ValueError(f"{source}: expected 2D or 3D labelId mask, got shape {arr.shape}")

    if arr.dtype != np.uint8:
        if np.any((arr < 0) | (arr > 255)):
            raise ValueError(f"{source}: labelId values outside [0, 255]")
        arr = arr.astype(np.uint8)

    mapped = LABEL_ID_TO_TRAIN_ID_LUT[arr]
    validate_train_ids(mapped, source=source)
    return mapped


def split_train_dev_indices(
    num_samples: int,
    dev_size: int = 300,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Deterministically carve a fixed dev subset from Cityscapes train indices.

    Validation data is never touched during tuning or checkpoint selection.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if dev_size < 0 or dev_size >= num_samples:
        raise ValueError(f"dev_size must be in [0, {num_samples - 1}], got {dev_size}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_samples).tolist()
    dev_indices = sorted(perm[:dev_size])
    train_indices = sorted(perm[dev_size:])
    return train_indices, dev_indices


def _detect_train_id_masks(mask_paths: Sequence[Path], max_files: int = 64) -> bool:
    """Detect masks already stored as trainIds (e.g. decoded by download_data.sh).

    Raw Cityscapes labelId masks are RGB, or single-channel with labelIds above 18
    (vegetation 21, sky 23, car 26, ...). Single-channel masks whose values all lie
    in {0..18, 255} are treated as trainIds so they are not mapped a second time.
    """
    for mask_path in list(mask_paths)[:max_files]:
        with Image.open(mask_path) as mk:
            arr = np.asarray(mk)
        if arr.ndim == 3:
            return False
        if np.any((arr > NUM_CLASSES - 1) & (arr != IGNORE_INDEX)):
            return False
    return True


@dataclass(frozen=True)
class SegmentationSample:
    """Single segmentation item returned by dataset loaders."""

    image_id: str
    image: np.ndarray  # HxWx3 uint8 RGB
    mask: np.ndarray  # HxW uint8 trainIds in {0..18, 255}
    meta: dict[str, Any]


class CityscapesDataset:
    """Loader for Cityscapes decoded local directories or HF Chris1/cityscapes_segmentation."""

    def __init__(
        self,
        root: str | Path | None = None,
        split: str = "validation",
        hf_dataset: Any | None = None,
        indices: Sequence[int] | None = None,
        masks_are_train_ids: bool | None = None,
        transform: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        if root is None and hf_dataset is None:
            raise ValueError("Either root or hf_dataset must be provided")
        self.split = split
        self.transform = transform
        self._hf_dataset = hf_dataset
        self._pairs: list[tuple[str, Path, Path]] = []

        if hf_dataset is not None:
            total = len(hf_dataset)
            self._indices = list(indices) if indices is not None else list(range(total))
        else:
            root_path = Path(root)  # type: ignore[arg-type]
            images_dir = root_path / "images" / split
            masks_dir = root_path / "masks" / split
            if not images_dir.is_dir() or not masks_dir.is_dir():
                raise FileNotFoundError(
                    f"Expected Cityscapes directories {images_dir} and {masks_dir}"
                )
            image_files = sorted(
                p for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
            pairs: list[tuple[str, Path, Path]] = []
            for img_path in image_files:
                mask_path = masks_dir / f"{img_path.stem}.png"
                if not mask_path.exists():
                    raise FileNotFoundError(f"Missing mask for {img_path.name}: {mask_path}")
                pairs.append((img_path.stem, img_path, mask_path))
            if not pairs:
                raise ValueError(f"No image/mask pairs found in {images_dir}")
            self._pairs = pairs
            if masks_are_train_ids is None:
                masks_are_train_ids = _detect_train_id_masks([m for _, _, m in pairs])
            total = len(pairs)
            self._indices = list(indices) if indices is not None else list(range(total))
        self.masks_are_train_ids = bool(masks_are_train_ids)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> SegmentationSample:
        raw_idx = self._indices[idx]
        if self._hf_dataset is not None:
            row = self._hf_dataset[raw_idx]
            image_id = str(row.get("id", f"cityscapes_{self.split}_{raw_idx:05d}"))
            image = np.asarray(row["image"].convert("RGB"), dtype=np.uint8)
            raw_mask = np.asarray(row["semantic_segmentation"])
        else:
            image_id, img_path, mask_path = self._pairs[raw_idx]
            with Image.open(img_path) as im:
                image = np.asarray(im.convert("RGB"), dtype=np.uint8)
            with Image.open(mask_path) as mk:
                raw_mask = np.asarray(mk)

        if self.masks_are_train_ids:
            mask = raw_mask.astype(np.uint8, copy=False)
            validate_train_ids(mask, source=image_id)
        else:
            mask = map_label_ids_to_train_ids(raw_mask, source=image_id)

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"{image_id}: image shape {image.shape[:2]} != mask shape {mask.shape}"
            )

        if self.transform is not None:
            image, mask = self.transform(image, mask)
            validate_train_ids(mask, source=f"{image_id} (transformed)")

        h, w = image.shape[:2]
        return SegmentationSample(
            image_id=image_id,
            image=image,
            mask=mask,
            meta={
                "dataset": "cityscapes",
                "split": self.split,
                "height": h,
                "width": w,
                "is_portrait": h > w,
            },
        )

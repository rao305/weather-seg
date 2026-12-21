"""BDD100K 10K Semantic Segmentation loader, luminance slicing, and optional metadata join."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from weather_seg.data.cityscapes import SegmentationSample, validate_train_ids


def compute_mean_luminance(image: np.ndarray) -> float:
    """Compute mean ITU-R BT.601 luminance in [0, 255] for an HxWx3 RGB image."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return float(luma.mean())


def build_luminance_slices(
    image_luminances: dict[str, float],
    low_light_fraction: float = 0.20,
) -> dict[str, Any]:
    """Deterministically partition image IDs into low-light/night vs. daytime slices.

    The darkest low_light_fraction of images by mean luminance form the
    low_light slice; remaining images form the daytime slice.
    Ties are broken deterministically by image ID.
    """
    if not image_luminances:
        raise ValueError("image_luminances must be non-empty")
    if not (0.0 < low_light_fraction < 1.0):
        raise ValueError(f"low_light_fraction must be in (0, 1), got {low_light_fraction}")

    ordered = sorted(image_luminances.items(), key=lambda kv: (kv[1], kv[0]))
    cutoff_count = max(1, int(round(len(ordered) * low_light_fraction)))
    low_items = ordered[:cutoff_count]
    day_items = ordered[cutoff_count:]

    threshold = float(low_items[-1][1])
    low_light_ids = [img_id for img_id, _ in low_items]
    daytime_ids = [img_id for img_id, _ in day_items]
    slice_by_id = {img_id: "low_light" for img_id in low_light_ids}
    slice_by_id.update({img_id: "daytime" for img_id in daytime_ids})

    return {
        "low_light_fraction": low_light_fraction,
        "threshold_luminance": threshold,
        "num_total": len(ordered),
        "num_low_light": len(low_light_ids),
        "num_daytime": len(daytime_ids),
        "low_light_ids": low_light_ids,
        "daytime_ids": daytime_ids,
        "slice_by_id": slice_by_id,
    }


def _extract_id_from_jsonl_row(row: dict[str, Any]) -> str | None:
    if "id" in row and row["id"]:
        return str(row["id"])
    for key in ("file_name", "image", "name"):
        val = row.get(key)
        if isinstance(val, str) and val:
            return Path(val).stem
    return None


def _extract_label_from_jsonl_row(row: dict[str, Any], preferred_keys: Sequence[str]) -> str | None:
    for key in preferred_keys:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return None


def load_bdd100k_attribute_metadata(
    period_jsonl_paths: Iterable[str | Path] = (),
    weather_jsonl_paths: Iterable[str | Path] = (),
    target_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Optionally join BDD100K-Period-Classification and BDD100K-Weather-Classification JSONLs.

    Returns a dictionary containing per-id attributes and join coverage statistics.
    """
    attributes: dict[str, dict[str, str]] = {}

    for path_like in period_jsonl_paths:
        path = Path(path_like)
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                img_id = _extract_id_from_jsonl_row(row)
                label = _extract_label_from_jsonl_row(row, ("timeofday", "period", "label"))
                if img_id and label:
                    attributes.setdefault(img_id, {})["period"] = label

    for path_like in weather_jsonl_paths:
        path = Path(path_like)
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                img_id = _extract_id_from_jsonl_row(row)
                label = _extract_label_from_jsonl_row(row, ("weather", "label"))
                if img_id and label:
                    attributes.setdefault(img_id, {})["weather"] = label

    coverage: dict[str, Any] = {}
    if target_ids is not None:
        id_list = list(target_ids)
        period_hits = sum(1 for i in id_list if "period" in attributes.get(i, {}))
        weather_hits = sum(1 for i in id_list if "weather" in attributes.get(i, {}))
        total = len(id_list)
        coverage = {
            "num_target": total,
            "period_matched": period_hits,
            "weather_matched": weather_hits,
            "period_coverage": (period_hits / total) if total else 0.0,
            "weather_coverage": (weather_hits / total) if total else 0.0,
        }

    return {"attributes": attributes, "coverage": coverage}


class BDD100KDataset:
    """Loader for dronefreak/BDD100K-Semantic-Segmentation snapshots.

    Supports arbitrary HxW frames including portrait (720x1280) images in val,
    and validates single-channel *_train_id.png masks directly against {0..18, 255}.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "val",
        attribute_map: dict[str, dict[str, str]] | None = None,
        luminance_slices: dict[str, str] | None = None,
        transform: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = "val" if split in {"val", "validation"} else split
        self.attribute_map = attribute_map or {}
        self.luminance_slices = luminance_slices or {}
        self.transform = transform
        self._pairs = self._discover_pairs()
        if not self._pairs:
            raise FileNotFoundError(
                f"No BDD100K image/mask pairs found under {self.root} for split '{self.split}'"
            )

    def _discover_pairs(self) -> list[tuple[str, Path, Path]]:
        meta_name = (
            "metadata_validation.jsonl" if self.split == "val" else f"metadata_{self.split}.jsonl"
        )
        for base in (self.root / "data", self.root):
            meta_path = base / meta_name
            if meta_path.is_file():
                pairs: list[tuple[str, Path, Path]] = []
                with meta_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        img_rel = row.get("file_name")
                        mask_rel = row.get("mask_file_name")
                        if not img_rel or not mask_rel:
                            continue
                        img_path = base / img_rel
                        mask_path = base / mask_rel
                        if img_path.is_file() and mask_path.is_file():
                            img_id = str(row.get("id") or img_path.stem)
                            pairs.append((img_id, img_path, mask_path))
                if pairs:
                    return sorted(pairs, key=lambda x: x[0])

        candidate_img_dirs = [
            self.root / "data" / "images_10k" / "10k" / self.split,
            self.root / "images" / "10k" / self.split,
            self.root / "images" / self.split,
        ]
        candidate_mask_dirs = [
            self.root / "data" / "seg_maps" / "labels" / self.split,
            self.root / "labels" / "sem_seg" / "masks" / self.split,
            self.root / "masks" / self.split,
        ]
        img_dir = next((d for d in candidate_img_dirs if d.is_dir()), None)
        mask_dir = next((d for d in candidate_mask_dirs if d.is_dir()), None)
        if img_dir is None or mask_dir is None:
            return []

        mask_by_id: dict[str, Path] = {}
        for mp in sorted(mask_dir.rglob("*.png")):
            stem = mp.stem
            if stem.endswith("_train_id"):
                stem = stem[: -len("_train_id")]
            mask_by_id[stem] = mp

        pairs = []
        for ip in sorted(img_dir.rglob("*")):
            if ip.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            img_id = ip.stem
            mp = mask_by_id.get(img_id)
            if mp is not None:
                pairs.append((img_id, ip, mp))
        return pairs

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> SegmentationSample:
        image_id, img_path, mask_path = self._pairs[idx]
        with Image.open(img_path) as im:
            image = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as mk:
            mask = np.asarray(mk)

        if mask.ndim == 3:
            if not (
                np.array_equal(mask[:, :, 0], mask[:, :, 1])
                and np.array_equal(mask[:, :, 0], mask[:, :, 2])
            ):
                raise ValueError(
                    f"{image_id}: expected single-channel trainId mask, got non-identical RGB mask"
                )
            mask = mask[:, :, 0]
        mask = mask.astype(np.uint8, copy=False)
        validate_train_ids(mask, source=image_id)

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"{image_id}: image shape {image.shape[:2]} != mask shape {mask.shape}"
            )

        if self.transform is not None:
            image, mask = self.transform(image, mask)
            validate_train_ids(mask, source=f"{image_id} (transformed)")

        h, w = image.shape[:2]
        attrs = self.attribute_map.get(image_id, {})
        return SegmentationSample(
            image_id=image_id,
            image=image,
            mask=mask,
            meta={
                "dataset": "bdd100k",
                "split": self.split,
                "height": h,
                "width": w,
                "is_portrait": h > w,
                "mean_luminance": compute_mean_luminance(image),
                "luminance_slice": self.luminance_slices.get(image_id),
                "period": attrs.get("period"),
                "weather": attrs.get("weather"),
            },
        )

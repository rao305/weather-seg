"""Lossless on-disk cache of seeded synthetic weather sweep images.

The held-out sweep applies the same deterministic corruption (condition, severity,
seed + dataset index) to the same Cityscapes images for every model. Caching each
corrupted image as a PNG lets later runs skip the CPU albumentations step while
feeding the model bit-identical uint8 RGB pixels.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from weather_seg.augment.weather import (
    SEVERITY_NAME_TO_LEVEL,
    SWEEP_CONDITIONS,
    apply_severity_corruption,
)

CACHE_META_NAME = "sweep_cache_meta.json"


def sweep_cache_path(
    cache_dir: str | Path,
    condition: str,
    severity: str | int,
    sample_idx: int,
) -> Path:
    """Return <cache_dir>/<condition>_s<level>/<sample_idx:05d>.png."""
    cond = condition.strip().lower()
    if cond not in SWEEP_CONDITIONS:
        raise ValueError(f"Unknown condition '{condition}'; expected one of {SWEEP_CONDITIONS}")
    if isinstance(severity, str):
        key = severity.strip().lower()
        if key not in SEVERITY_NAME_TO_LEVEL:
            raise ValueError(f"Unknown severity '{severity}'")
        level = SEVERITY_NAME_TO_LEVEL[key]
    else:
        level = int(severity)
    if level == 0:
        raise ValueError("The clean condition is not part of the corrupted sweep cache")
    return Path(cache_dir) / f"{cond}_s{level}" / f"{int(sample_idx):05d}.png"


def save_sweep_image(path: str | Path, image: np.ndarray, compress_level: int = 1) -> Path:
    """Write a uint8 RGB image losslessly as PNG via a temp file and atomic rename."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    Image.fromarray(arr, mode="RGB").save(tmp_path, format="PNG", compress_level=compress_level)
    os.replace(tmp_path, out_path)
    return out_path


def load_sweep_image(path: str | Path) -> np.ndarray:
    """Load a cached PNG back as an HxWx3 uint8 RGB array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_or_generate_sweep_image(
    image: np.ndarray,
    condition: str,
    severity: str | int,
    seed: int,
    sample_idx: int,
    cache_dir: str | Path | None,
) -> np.ndarray:
    """Return the cached corruption if present, otherwise generate (and cache) it."""
    if cache_dir is None:
        return apply_severity_corruption(image, condition=condition, severity=severity, seed=seed)
    path = sweep_cache_path(cache_dir, condition, severity, sample_idx)
    if path.is_file():
        cached = load_sweep_image(path)
        if cached.shape != np.asarray(image).shape:
            raise ValueError(
                f"Cached sweep image {path} has shape {cached.shape}, "
                f"expected {np.asarray(image).shape}; the cache was built from different data"
            )
        return cached
    corrupted = apply_severity_corruption(image, condition=condition, severity=severity, seed=seed)
    save_sweep_image(path, corrupted)
    return corrupted


def check_or_write_cache_meta(cache_dir: str | Path, meta: dict[str, Any]) -> None:
    """Record sweep settings in the cache dir, or fail if an existing cache used others."""
    meta_path = Path(cache_dir) / CACHE_META_NAME
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        mismatched = {
            key: (existing.get(key), value)
            for key, value in meta.items()
            if existing.get(key) != value
        }
        if mismatched:
            raise ValueError(
                f"Sweep cache {cache_dir} was built with different settings "
                f"(cached, requested): {mismatched}"
            )
        return
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

"""Unified 1024x1024 sliding-window inference supporting arbitrary and portrait frames."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from PIL import Image


def compute_window_starts(length: int, window_size: int, stride: int) -> list[int]:
    """Compute sorted window start offsets covering [0, length)."""
    if length <= 0 or window_size <= 0 or stride <= 0:
        raise ValueError(
            f"length ({length}), window_size ({window_size}), and stride ({stride}) must be > 0"
        )
    if length <= window_size:
        return [0]
    starts = list(range(0, length - window_size + 1, stride))
    last_start = length - window_size
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def _resize_image_rgb(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    pil = Image.fromarray(image, mode="RGB")
    resized = pil.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _resize_logits_chw(logits: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    num_classes = logits.shape[0]
    out = np.empty((num_classes, target_h, target_w), dtype=np.float32)
    for c in range(num_classes):
        pil = Image.fromarray(logits[c], mode="F")
        resized = pil.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        out[c] = np.asarray(resized, dtype=np.float32)
    return out


def sliding_window_inference(
    image: np.ndarray,
    predict_window_logits: Callable[[np.ndarray], np.ndarray],
    window_size: int = 1024,
    stride: int = 768,
    num_classes: int = 19,
    small_frame_policy: Literal["pad", "resize_short_side"] = "pad",
    predict_batch_logits: Callable[[list[np.ndarray]], np.ndarray] | None = None,
    window_batch_size: int = 1,
) -> np.ndarray:
    """Run sliding-window inference over an arbitrary HxWx3 RGB frame.

    Overlapping window logits are averaged before returning [num_classes, H, W].

    When predict_batch_logits is given, up to window_batch_size windows are passed
    to it together as a list of crops, and it must return [N, num_classes, window, window].
    Otherwise each window is passed to predict_window_logits on its own. Both paths
    stitch windows in the same order, so they produce identical averaged logits.
    Frames smaller than window_size along either axis (including 720x1280 landscape
    and 1280x720 portrait BDD100K frames) are handled cleanly via small_frame_policy.
    """
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB uint8 image, got shape {arr.shape}")

    orig_h, orig_w = arr.shape[:2]
    work = arr
    resized_for_short_side = False

    if small_frame_policy == "resize_short_side" and min(orig_h, orig_w) < window_size:
        scale = window_size / float(min(orig_h, orig_w))
        new_h = max(window_size, int(round(orig_h * scale)))
        new_w = max(window_size, int(round(orig_w * scale)))
        work = _resize_image_rgb(arr, new_h, new_w)
        resized_for_short_side = True
    elif small_frame_policy == "pad":
        pad_h = max(0, window_size - orig_h)
        pad_w = max(0, window_size - orig_w)
        if pad_h > 0 or pad_w > 0:
            work = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)
    elif small_frame_policy not in {"pad", "resize_short_side"}:
        raise ValueError(f"Unknown small_frame_policy: {small_frame_policy}")

    work_h, work_w = work.shape[:2]
    y_starts = compute_window_starts(work_h, window_size, stride)
    x_starts = compute_window_starts(work_w, window_size, stride)

    acc_logits = np.zeros((num_classes, work_h, work_w), dtype=np.float32)
    counts = np.zeros((work_h, work_w), dtype=np.float32)

    windows = [(y0, x0) for y0 in y_starts for x0 in x_starts]
    expected = (num_classes, window_size, window_size)

    if predict_batch_logits is None or window_batch_size <= 1:
        for y0, x0 in windows:
            crop = work[y0 : y0 + window_size, x0 : x0 + window_size]
            win_logits = np.asarray(predict_window_logits(crop), dtype=np.float32)
            if win_logits.shape != expected:
                raise ValueError(
                    f"Window predictor returned shape {win_logits.shape}, expected {expected}"
                )
            acc_logits[:, y0 : y0 + window_size, x0 : x0 + window_size] += win_logits
            counts[y0 : y0 + window_size, x0 : x0 + window_size] += 1.0
    else:
        batch_size = int(window_batch_size)
        for start in range(0, len(windows), batch_size):
            chunk = windows[start : start + batch_size]
            crops = [work[y0 : y0 + window_size, x0 : x0 + window_size] for y0, x0 in chunk]
            batch_logits = np.asarray(predict_batch_logits(crops), dtype=np.float32)
            if batch_logits.shape != (len(chunk), *expected):
                raise ValueError(
                    f"Batched window predictor returned shape {batch_logits.shape}, "
                    f"expected {(len(chunk), *expected)}"
                )
            for (y0, x0), win_logits in zip(chunk, batch_logits, strict=True):
                acc_logits[:, y0 : y0 + window_size, x0 : x0 + window_size] += win_logits
                counts[y0 : y0 + window_size, x0 : x0 + window_size] += 1.0

    averaged = acc_logits / np.maximum(counts[None, :, :], 1.0)
    if resized_for_short_side:
        return _resize_logits_chw(averaged, orig_h, orig_w)
    return averaged[:, :orig_h, :orig_w]

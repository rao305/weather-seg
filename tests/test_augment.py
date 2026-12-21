"""Unit tests for adverse-weather training and severity-sweep augmentations."""

from __future__ import annotations

import numpy as np
import pytest

from weather_seg.augment import (
    SWEEP_CONDITIONS,
    SWEEP_SEVERITIES,
    apply_severity_corruption,
    build_training_weather_pipeline,
)


def _make_sample_image(h: int = 128, w: int = 192) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(40, 220, size=(h, w, 3), dtype=np.uint8)


def test_training_weather_pipeline_preserves_shape_dtype_and_mask() -> None:
    img = _make_sample_image()
    mask = np.zeros((128, 192), dtype=np.uint8)
    mask[64:, :] = 1

    pipe_a = build_training_weather_pipeline(p_weather=1.0, seed=123)
    pipe_b = build_training_weather_pipeline(p_weather=1.0, seed=123)
    out_a = pipe_a(image=img, mask=mask)
    out_b = pipe_b(image=img, mask=mask)

    assert out_a["image"].shape == img.shape
    assert out_a["image"].dtype == np.uint8
    assert np.array_equal(out_a["mask"], mask)
    assert np.array_equal(out_a["image"], out_b["image"])


@pytest.mark.parametrize("condition", SWEEP_CONDITIONS)
@pytest.mark.parametrize("severity", SWEEP_SEVERITIES)
def test_severity_sweep_deterministic_and_valid(condition: str, severity: str) -> None:
    img = _make_sample_image()
    out_1 = apply_severity_corruption(img, condition=condition, severity=severity, seed=2026)
    out_2 = apply_severity_corruption(img, condition=condition, severity=severity, seed=2026)

    assert out_1.shape == img.shape
    assert out_1.dtype == np.uint8
    assert np.array_equal(out_1, out_2)
    if severity == "clean":
        assert np.array_equal(out_1, img)
    else:
        assert not np.array_equal(out_1, img)


def test_severity_sweep_rejects_unknown_inputs() -> None:
    img = _make_sample_image(64, 64)
    with pytest.raises(ValueError, match="Unknown condition"):
        apply_severity_corruption(img, condition="hail", severity="mild", seed=1)
    with pytest.raises(ValueError, match="Unknown severity"):
        apply_severity_corruption(img, condition="fog", severity="extreme", seed=1)

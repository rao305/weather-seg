"""Realistic adverse-weather augmentation for training and seeded severity-sweep evaluation."""

from __future__ import annotations

import albumentations as A
import numpy as np

SWEEP_CONDITIONS: tuple[str, ...] = ("fog", "night", "rain", "snow", "glare")
SWEEP_SEVERITIES: tuple[str, ...] = ("clean", "mild", "moderate", "severe")
SEVERITY_NAME_TO_LEVEL: dict[str, int] = {
    "clean": 0,
    "mild": 1,
    "moderate": 3,
    "severe": 5,
}
_LEVEL_TO_NAME: dict[int, str] = {v: k for k, v in SEVERITY_NAME_TO_LEVEL.items()}


def build_training_weather_pipeline(
    p_weather: float = 0.8,
    seed: int | None = None,
) -> A.Compose:
    """Build the training adverse-weather augmentation pipeline.

    Applies one primary adverse-weather effect (fog, night darkening, rain,
    snow, or glare/sunflare) with probability p_weather, plus optional
    secondary camera blur (motion or defocus). Masks are passed through unchanged.
    """
    if not (0.0 <= p_weather <= 1.0):
        raise ValueError(f"p_weather must be in [0, 1], got {p_weather}")

    night_block = A.Sequential(
        [
            A.RandomGamma(gamma_limit=(150, 260), p=1.0),
            A.RandomBrightnessContrast(
                brightness_limit=(-0.45, -0.20),
                contrast_limit=(-0.25, 0.15),
                p=1.0,
            ),
            A.GaussNoise(std_range=(0.02, 0.07), p=0.7),
        ],
        p=1.0,
    )

    primary_weather = A.OneOf(
        [
            A.RandomFog(fog_coef_range=(0.25, 0.75), alpha_coef=0.10, p=1.0),
            night_block,
            A.RandomRain(
                slant_range=(-12, 12),
                drop_length=18,
                drop_width=1,
                blur_value=5,
                brightness_coefficient=0.75,
                rain_type="heavy",
                p=1.0,
            ),
            A.RandomSnow(
                snow_point_range=(0.15, 0.45),
                brightness_coeff=2.2,
                method="bleach",
                p=1.0,
            ),
            A.RandomSunFlare(
                flare_roi=(0.0, 0.0, 1.0, 0.55),
                src_radius=260,
                num_flare_circles_range=(4, 8),
                method="overlay",
                p=1.0,
            ),
        ],
        p=p_weather,
    )

    secondary_blur = A.OneOf(
        [
            A.MotionBlur(blur_limit=(3, 9), p=1.0),
            A.Defocus(radius=(2, 5), alias_blur=(0.1, 0.35), p=1.0),
        ],
        p=0.35,
    )

    return A.Compose([primary_weather, secondary_blur], seed=seed)


def _normalize_severity(severity: str | int) -> int:
    if isinstance(severity, str):
        key = severity.strip().lower()
        if key not in SEVERITY_NAME_TO_LEVEL:
            raise ValueError(
                f"Unknown severity '{severity}'; expected one of {tuple(SEVERITY_NAME_TO_LEVEL)}"
            )
        return SEVERITY_NAME_TO_LEVEL[key]
    if severity in _LEVEL_TO_NAME:
        return severity
    raise ValueError(
        f"Unsupported numeric severity {severity}; expected one of {tuple(_LEVEL_TO_NAME)}"
    )


def build_severity_pipeline(
    condition: str,
    severity: str | int,
    seed: int,
) -> A.Compose:
    """Build a deterministic single-condition severity-sweep transform."""
    cond = condition.strip().lower()
    if cond not in SWEEP_CONDITIONS:
        raise ValueError(f"Unknown condition '{condition}'; expected one of {SWEEP_CONDITIONS}")
    level = _normalize_severity(severity)
    if level == 0:
        return A.Compose([], seed=seed)

    transforms: list[A.BasicTransform] = []
    if cond == "fog":
        params = {
            1: ((0.20, 0.25), 0.07),
            3: ((0.45, 0.52), 0.10),
            5: ((0.72, 0.80), 0.14),
        }[level]
        transforms.append(A.RandomFog(fog_coef_range=params[0], alpha_coef=params[1], p=1.0))
    elif cond == "night":
        params = {
            1: ((135, 145), (-0.18, -0.14), (0.01, 0.02)),
            3: ((185, 200), (-0.32, -0.28), (0.03, 0.04)),
            5: ((245, 265), (-0.48, -0.42), (0.06, 0.08)),
        }[level]
        transforms.extend(
            [
                A.RandomGamma(gamma_limit=params[0], p=1.0),
                A.RandomBrightnessContrast(
                    brightness_limit=params[1],
                    contrast_limit=(-0.15, -0.05),
                    p=1.0,
                ),
                A.GaussNoise(std_range=params[2], p=1.0),
            ]
        )
    elif cond == "rain":
        params = {
            1: ("drizzle", 12, 3, 0.88),
            3: ("heavy", 20, 5, 0.74),
            5: ("torrential", 28, 7, 0.60),
        }[level]
        transforms.append(
            A.RandomRain(
                slant_range=(-10, 10),
                drop_length=params[1],
                drop_width=1,
                blur_value=params[2],
                brightness_coefficient=params[3],
                rain_type=params[0],
                p=1.0,
            )
        )
    elif cond == "snow":
        params = {
            1: ((0.12, 0.16), 1.8),
            3: ((0.28, 0.34), 2.3),
            5: ((0.46, 0.54), 2.8),
        }[level]
        transforms.append(
            A.RandomSnow(
                snow_point_range=params[0],
                brightness_coeff=params[1],
                method="bleach",
                p=1.0,
            )
        )
    elif cond == "glare":
        params = {
            1: (160, (3, 4)),
            3: (280, (5, 7)),
            5: (400, (8, 10)),
        }[level]
        transforms.append(
            A.RandomSunFlare(
                flare_roi=(0.1, 0.0, 0.9, 0.5),
                src_radius=params[0],
                num_flare_circles_range=params[1],
                method="overlay",
                p=1.0,
            )
        )

    return A.Compose(transforms, seed=seed)


def apply_severity_corruption(
    image: np.ndarray,
    condition: str,
    severity: str | int,
    seed: int,
) -> np.ndarray:
    """Deterministically apply a single synthetic weather corruption to an RGB image."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint8 RGB image, got shape {arr.shape}")
    pipeline = build_severity_pipeline(condition=condition, severity=severity, seed=seed)
    out = pipeline(image=arr)["image"]
    return np.asarray(out, dtype=np.uint8)

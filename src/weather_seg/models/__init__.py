"""Unified segmentation model registry and wrappers."""

from weather_seg.models.registry import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_SPECS,
    ModelSpec,
    SegmentationModelWrapper,
    count_parameters,
    load_segmentation_model,
    normalize_rgb_to_tensor,
)

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MODEL_SPECS",
    "ModelSpec",
    "SegmentationModelWrapper",
    "count_parameters",
    "load_segmentation_model",
    "normalize_rgb_to_tensor",
]

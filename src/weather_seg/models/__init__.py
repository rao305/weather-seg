"""Unified segmentation model registry and wrappers."""

from weather_seg.models.registry import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_SPECS,
    ModelSpec,
    SegmentationModelWrapper,
    build_eomt_patch_offsets,
    count_parameters,
    load_checkpoint_into_wrapper,
    load_segmentation_model,
    normalize_rgb_to_tensor,
)

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MODEL_SPECS",
    "ModelSpec",
    "SegmentationModelWrapper",
    "build_eomt_patch_offsets",
    "load_checkpoint_into_wrapper",
    "count_parameters",
    "load_segmentation_model",
    "normalize_rgb_to_tensor",
]

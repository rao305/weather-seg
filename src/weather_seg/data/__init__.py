"""Dataset loaders and label-mapping utilities."""

from weather_seg.data.acdc import ACDCDataset
from weather_seg.data.bdd100k import (
    BDD100KDataset,
    build_luminance_slices,
    compute_mean_luminance,
    load_bdd100k_attribute_metadata,
)
from weather_seg.data.cityscapes import (
    CITYSCAPES_CLASSES,
    IGNORE_INDEX,
    LABEL_ID_TO_TRAIN_ID_LUT,
    NUM_CLASSES,
    ROAD_CLASS_ID,
    SIDEWALK_CLASS_ID,
    CityscapesDataset,
    map_label_ids_to_train_ids,
    split_train_dev_indices,
    validate_train_ids,
)

__all__ = [
    "ACDCDataset",
    "BDD100KDataset",
    "CITYSCAPES_CLASSES",
    "CityscapesDataset",
    "IGNORE_INDEX",
    "LABEL_ID_TO_TRAIN_ID_LUT",
    "NUM_CLASSES",
    "ROAD_CLASS_ID",
    "SIDEWALK_CLASS_ID",
    "build_luminance_slices",
    "compute_mean_luminance",
    "load_bdd100k_attribute_metadata",
    "map_label_ids_to_train_ids",
    "split_train_dev_indices",
    "validate_train_ids",
]

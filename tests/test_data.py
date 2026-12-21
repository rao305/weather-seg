"""Unit tests for Cityscapes, BDD100K, and ACDC dataset loaders and Gate G1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from weather_seg.data import (
    CITYSCAPES_CLASSES,
    IGNORE_INDEX,
    NUM_CLASSES,
    ROAD_CLASS_ID,
    SIDEWALK_CLASS_ID,
    ACDCDataset,
    BDD100KDataset,
    CityscapesDataset,
    build_luminance_slices,
    compute_mean_luminance,
    load_bdd100k_attribute_metadata,
    map_label_ids_to_train_ids,
    split_train_dev_indices,
    validate_train_ids,
)


def test_cityscapes_lut_official_mapping_and_g1() -> None:
    assert len(CITYSCAPES_CLASSES) == NUM_CLASSES == 19
    assert CITYSCAPES_CLASSES[ROAD_CLASS_ID] == "road"
    assert CITYSCAPES_CLASSES[SIDEWALK_CLASS_ID] == "sidewalk"

    label_ids = np.arange(34, dtype=np.uint8).reshape(2, 17)
    rgb_mask = np.stack([label_ids, label_ids, label_ids], axis=-1)
    mapped = map_label_ids_to_train_ids(rgb_mask, source="unit_test")

    validate_train_ids(mapped, source="unit_test")
    assert mapped[0, 7] == 0
    assert mapped[0, 8] == 1
    assert mapped[1, 16] == 18
    assert mapped[0, 0] == IGNORE_INDEX
    assert mapped[0, 6] == IGNORE_INDEX
    assert mapped[1, 12] == IGNORE_INDEX
    assert set(np.unique(mapped).tolist()) == set(range(19)) | {255}


def test_cityscapes_rejects_mismatched_rgb_mask_and_bad_train_ids() -> None:
    bad_rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    bad_rgb[:, :, 1] = 7
    with pytest.raises(ValueError, match="not identical"):
        map_label_ids_to_train_ids(bad_rgb)

    bad_train = np.array([[0, 19], [1, 255]], dtype=np.uint8)
    with pytest.raises(ValueError, match="invalid trainId"):
        validate_train_ids(bad_train)


def test_cityscapes_train_dev_split_is_deterministic_and_disjoint() -> None:
    train_a, dev_a = split_train_dev_indices(num_samples=100, dev_size=20, seed=42)
    train_b, dev_b = split_train_dev_indices(num_samples=100, dev_size=20, seed=42)
    assert train_a == train_b
    assert dev_a == dev_b
    assert len(dev_a) == 20
    assert len(train_a) == 80
    assert set(train_a).isdisjoint(dev_a)
    assert set(train_a) | set(dev_a) == set(range(100))


def test_cityscapes_local_dir_loader(tmp_path: Path) -> None:
    img_dir = tmp_path / "images" / "validation"
    mask_dir = tmp_path / "masks" / "validation"
    img_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    img = np.full((16, 32, 3), 120, dtype=np.uint8)
    mask_lbl = np.full((16, 32), 7, dtype=np.uint8)
    mask_lbl[:4, :] = 0
    mask_rgb = np.stack([mask_lbl, mask_lbl, mask_lbl], axis=-1)

    Image.fromarray(img).save(img_dir / "sample_0001.png")
    Image.fromarray(mask_rgb).save(mask_dir / "sample_0001.png")

    ds = CityscapesDataset(root=tmp_path, split="validation")
    assert len(ds) == 1
    sample = ds[0]
    assert sample.image_id == "sample_0001"
    assert sample.image.shape == (16, 32, 3)
    assert sample.mask.shape == (16, 32)
    assert sample.mask[0, 0] == IGNORE_INDEX
    assert sample.mask[8, 8] == ROAD_CLASS_ID


def test_bdd100k_loader_handles_portrait_and_landscape_and_slicing(tmp_path: Path) -> None:
    img_dir = tmp_path / "data" / "images_10k" / "10k" / "val" / "shard_000"
    mask_dir = tmp_path / "data" / "seg_maps" / "labels" / "val" / "shard_000"
    img_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    specs = [
        ("frame_dark_portrait", (40, 24), 20),
        ("frame_mid_1", (24, 40), 100),
        ("frame_mid_2", (24, 40), 140),
        ("frame_bright_1", (24, 40), 200),
        ("frame_bright_2", (24, 40), 230),
    ]
    luma_map: dict[str, float] = {}
    for img_id, (h, w), val in specs:
        img = np.full((h, w, 3), val, dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[:4, :] = 255
        Image.fromarray(img).save(img_dir / f"{img_id}.jpg")
        Image.fromarray(mask, mode="L").save(mask_dir / f"{img_id}_train_id.png")
        luma_map[img_id] = compute_mean_luminance(img)

    slices = build_luminance_slices(luma_map, low_light_fraction=0.20)
    assert slices["low_light_ids"] == ["frame_dark_portrait"]
    assert len(slices["daytime_ids"]) == 4

    period_jsonl = tmp_path / "period.jsonl"
    period_jsonl.write_text(
        json.dumps({"id": "frame_dark_portrait", "label": "night"}) + "\n",
        encoding="utf-8",
    )
    meta_join = load_bdd100k_attribute_metadata(
        period_jsonl_paths=[period_jsonl],
        target_ids=list(luma_map.keys()),
    )
    assert meta_join["coverage"]["period_matched"] == 1
    assert meta_join["coverage"]["period_coverage"] == pytest.approx(0.2)

    ds = BDD100KDataset(
        root=tmp_path,
        split="val",
        attribute_map=meta_join["attributes"],
        luminance_slices=slices["slice_by_id"],
    )
    assert len(ds) == 5
    by_id = {ds[i].image_id: ds[i] for i in range(len(ds))}
    portrait = by_id["frame_dark_portrait"]
    assert portrait.image.shape == (40, 24, 3)
    assert portrait.mask.shape == (40, 24)
    assert portrait.meta["is_portrait"] is True
    assert portrait.meta["luminance_slice"] == "low_light"
    assert portrait.meta["period"] == "night"
    assert by_id["frame_bright_2"].meta["is_portrait"] is False
    assert by_id["frame_bright_2"].meta["luminance_slice"] == "daytime"


def test_acdc_optional_hook(tmp_path: Path) -> None:
    rgb_dir = tmp_path / "rgb_anon" / "fog" / "val" / "GOPR0475"
    gt_dir = tmp_path / "gt" / "fog" / "val" / "GOPR0475"
    rgb_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)

    Image.fromarray(np.full((16, 24, 3), 90, dtype=np.uint8)).save(
        rgb_dir / "GOPR0475_frame_000001_rgb_anon.png"
    )
    Image.fromarray(np.zeros((16, 24), dtype=np.uint8), mode="L").save(
        gt_dir / "GOPR0475_frame_000001_gt_labelTrainIds.png"
    )

    ds = ACDCDataset(acdc_dir=tmp_path, split="val")
    assert len(ds) == 1
    assert ds[0].meta["condition"] == "fog"


def test_cityscapes_local_dir_loader_detects_decoded_train_id_masks(tmp_path: Path) -> None:
    img_dir = tmp_path / "images" / "validation"
    mask_dir = tmp_path / "masks" / "validation"
    img_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    img = np.full((16, 32, 3), 120, dtype=np.uint8)
    train_mask = np.full((16, 32), ROAD_CLASS_ID, dtype=np.uint8)
    train_mask[:4, :] = IGNORE_INDEX
    train_mask[4:8, :] = 8  # vegetation

    Image.fromarray(img).save(img_dir / "sample_0001.png")
    Image.fromarray(train_mask, mode="L").save(mask_dir / "sample_0001.png")

    ds = CityscapesDataset(root=tmp_path, split="validation")
    assert ds.masks_are_train_ids is True
    sample = ds[0]
    assert sample.mask[0, 0] == IGNORE_INDEX
    assert sample.mask[5, 5] == 8
    assert sample.mask[12, 12] == ROAD_CLASS_ID

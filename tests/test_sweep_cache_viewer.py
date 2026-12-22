"""Tests for the bit-exact sweep cache, ONNX eval backend, and viewer sample renderer."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from weather_seg.augment import SWEEP_CONDITIONS, apply_severity_corruption
from weather_seg.augment.sweep_cache import (
    check_or_write_cache_meta,
    load_or_generate_sweep_image,
    load_sweep_image,
    sweep_cache_path,
)
from weather_seg.data import NUM_CLASSES
from weather_seg.models import MODEL_SPECS, SegmentationModelWrapper

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"pm_{name}", REPO_ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


eval_cli = _load_script("eval")
precache_cli = _load_script("precache_weather_sweep")
viewer_cli = _load_script("render_viewer_samples")


class _TinySegNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(3, NUM_CLASSES, kernel_size=3, padding=1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.conv(pixel_values)


def _write_cityscapes_fixture(root: Path, count: int, h: int, w: int) -> None:
    (root / "images" / "validation").mkdir(parents=True)
    (root / "masks" / "validation").mkdir(parents=True)
    rng = np.random.default_rng(3)
    for i in range(count):
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        mask = rng.integers(0, NUM_CLASSES, size=(h, w), dtype=np.uint8)
        Image.fromarray(img).save(root / "images" / "validation" / f"img_{i:03d}.png")
        Image.fromarray(mask).save(root / "masks" / "validation" / f"img_{i:03d}.png")


def _fake_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        eval_cli,
        "load_segmentation_model",
        lambda model_key, device="cpu", checkpoint_path=None: SegmentationModelWrapper(
            MODEL_SPECS[model_key], _TinySegNet()
        ),
    )


def test_sweep_cache_roundtrip_is_bit_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(40, 80, 3), dtype=np.uint8)
    for cond in SWEEP_CONDITIONS:
        for sev in ("mild", "moderate", "severe"):
            direct = apply_severity_corruption(image, cond, sev, seed=2026 + 7)
            miss = load_or_generate_sweep_image(image, cond, sev, 2026 + 7, 7, tmp_path)
            hit = load_or_generate_sweep_image(
                np.zeros_like(image), cond, sev, 2026 + 7, 7, tmp_path
            )
            assert np.array_equal(direct, miss)
            assert np.array_equal(direct, hit)
            assert hit.dtype == np.uint8 and hit.shape == image.shape
    path = sweep_cache_path(tmp_path, "fog", "moderate", 7)
    assert path == tmp_path / "fog_s3" / "00007.png"
    assert np.array_equal(load_sweep_image(path), apply_severity_corruption(image, "fog", 3, 2033))


def test_sweep_cache_meta_rejects_different_seed(tmp_path: Path) -> None:
    check_or_write_cache_meta(tmp_path, {"sweep_seed": 2026})
    check_or_write_cache_meta(tmp_path, {"sweep_seed": 2026})
    with pytest.raises(ValueError, match="different settings"):
        check_or_write_cache_meta(tmp_path, {"sweep_seed": 1})


def test_precache_and_eval_with_cache_match_uncached_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "cityscapes"
    _write_cityscapes_fixture(data_root, 6, 32, 64)
    _fake_loader(monkeypatch)
    cache_dir = tmp_path / "cache"

    precache_cli.main(
        [
            "--data-dir",
            str(data_root),
            "--cache-dir",
            str(cache_dir),
            "--sweep-max-images",
            "4",
            "--workers",
            "2",
        ]
    )
    cached_files = sorted(cache_dir.glob("*/*.png"))
    assert len(cached_files) == 4 * 5 * 3
    # Strided subset of 4 out of 6 images is [0, 2, 3, 5]; names use dataset indices.
    assert sorted(p.name for p in (cache_dir / "fog_s1").glob("*.png")) == [
        "00000.png",
        "00002.png",
        "00003.png",
        "00005.png",
    ]

    base_args = [
        "--model",
        "segformer_b0",
        "--dataset",
        "cityscapes_sweep",
        "--data-dir",
        str(data_root),
        "--sweep-max-images",
        "4",
        "--window-size",
        "32",
        "--stride",
        "16",
        "--device",
        "cpu",
    ]
    uncached = tmp_path / "uncached.json"
    cached = tmp_path / "cached.json"
    lazy = tmp_path / "lazy.json"
    eval_cli.main([*base_args, "--output", str(uncached)])
    eval_cli.main([*base_args, "--sweep-cache-dir", str(cache_dir), "--output", str(cached)])
    lazy_dir = tmp_path / "lazy_cache"
    eval_cli.main([*base_args, "--sweep-cache-dir", str(lazy_dir), "--output", str(lazy)])

    a = json.loads(uncached.read_text())
    b = json.loads(cached.read_text())
    c = json.loads(lazy.read_text())
    assert a["sweep"] == b["sweep"] == c["sweep"]
    assert a["mean_sweep_miou"] == b["mean_sweep_miou"]
    assert b["sweep_cache_dir"] == str(cache_dir)
    assert len(sorted(lazy_dir.glob("*/*.png"))) == 60

    from weather_seg.data import CityscapesDataset

    ds = CityscapesDataset(root=data_root, split="validation")
    for path in cached_files:
        cond, level = path.parent.name.split("_s")
        idx = int(path.stem)
        expected = apply_severity_corruption(ds[idx].image, cond, int(level), 2026 + idx)
        assert np.array_equal(load_sweep_image(path), expected)
        assert np.array_equal(load_sweep_image(lazy_dir / path.parent.name / path.name), expected)


def test_eval_cli_scores_onnx_model(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    from weather_seg.export import export_fp32_onnx

    data_root = tmp_path / "cityscapes"
    _write_cityscapes_fixture(data_root, 3, 32, 64)
    wrapper = SegmentationModelWrapper(MODEL_SPECS["segformer_b0"], _TinySegNet()).eval()
    onnx_path = export_fp32_onnx(wrapper, tmp_path / "tiny.onnx", input_shape=(1, 3, 32, 32))

    common = [
        "--model",
        "segformer_b0",
        "--dataset",
        "cityscapes",
        "--data-dir",
        str(data_root),
        "--window-size",
        "32",
        "--stride",
        "16",
        "--device",
        "cpu",
    ]
    out = tmp_path / "onnx.json"
    eval_cli.main([*common, "--onnx-path", str(onnx_path), "--output", str(out)])
    report = json.loads(out.read_text())
    assert report["inference"]["runtime"] == "onnxruntime"
    assert report["inference"]["provider"] == "CPUExecutionProvider"
    assert report["inference"]["window_batch_size"] == 1

    from weather_seg.data import CityscapesDataset
    from weather_seg.eval import ConfusionMatrixMetrics, sliding_window_inference
    from weather_seg.models import normalize_rgb_to_tensor

    ds = CityscapesDataset(root=data_root, split="validation")
    metrics = ConfusionMatrixMetrics()
    for i in range(len(ds)):
        sample = ds[i]

        def predict(crop: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return wrapper(normalize_rgb_to_tensor(crop)).numpy()[0]

        logits = sliding_window_inference(sample.image, predict, window_size=32, stride=16)
        metrics.update(np.argmax(logits, axis=0), sample.mask)
    assert report["metrics"]["miou"] == metrics.compute()["miou"]


def test_colorize_and_overlay_blending() -> None:
    labels = np.array([[0, 1], [10, 255]], dtype=np.uint8)
    colors = viewer_cli.colorize_train_ids(labels)
    assert colors.shape == (2, 2, 3) and colors.dtype == np.uint8
    assert tuple(colors[0, 0]) == (128, 64, 128)
    assert tuple(colors[0, 1]) == (244, 35, 232)
    assert tuple(colors[1, 0]) == (70, 130, 180)

    image = np.full((2, 2, 3), 200, dtype=np.uint8)
    assert np.array_equal(viewer_cli.blend_overlay(image, labels, alpha=0.0), image)
    full = viewer_cli.blend_overlay(image, labels, alpha=1.0)
    assert tuple(full[0, 0]) == (128, 64, 128)
    assert tuple(full[1, 1]) == (200, 200, 200)  # ignore pixels keep the image
    half = viewer_cli.blend_overlay(image, labels, alpha=0.5)
    assert tuple(half[0, 0]) == (164, 132, 164)
    with pytest.raises(ValueError):
        viewer_cli.blend_overlay(image, labels, alpha=1.5)


def test_viewer_asset_writer_and_gallery_selection(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(64, 128, 3), dtype=np.uint8)
    mask = rng.integers(0, NUM_CLASSES, size=(64, 128), dtype=np.uint8)
    pred = rng.integers(0, NUM_CLASSES, size=(64, 128), dtype=np.uint8)
    files = viewer_cli.write_sample_assets(
        tmp_path, "sweep/scene00000/clean_s0", image, mask, pred, pred, 64, 0.55
    )
    assert set(files) == {"rgb", "gt", "a1", "a4"}
    for rel in files.values():
        with Image.open(tmp_path / rel) as im:
            assert im.size == (64, 32)
    assert viewer_cli.target_size((128, 64, 3), 1024) == (512, 1024)

    def rec(idx: int, slice_name: str, a1: float, a4: float) -> dict:
        return {
            "index": idx,
            "image_id": f"b{idx}",
            "slice": slice_name,
            "a1": {"road_iou": a1, "miou": a1},
            "a4": {"road_iou": a4, "miou": a4},
        }

    records = [
        rec(0, "low_light", 40.0, 70.0),
        rec(1, "low_light", 50.0, 60.0),
        rec(2, "daytime", 80.0, 85.0),
        rec(3, "daytime", 70.0, 20.0),
        rec(4, "low_light", 30.0, 10.0),
        rec(5, "daytime", 60.0, 35.0),
    ]
    gallery = viewer_cli.select_bdd_gallery(records, num_wins=2, num_failures=3)
    wins = [g["index"] for g in gallery if g["category"] == "low_light_win"]
    fails = [g["index"] for g in gallery if g["category"] == "a4_failure"]
    assert wins == [0, 1]
    assert fails == [4, 3, 5]
    assert "below A1" in viewer_cli.failure_note(gallery[2])

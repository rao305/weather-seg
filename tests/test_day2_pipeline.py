"""Tests for batched sliding-window eval, AMP, checkpoint loading, and A4 crop alignment."""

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

from weather_seg.data import NUM_CLASSES
from weather_seg.data.cityscapes import SegmentationSample
from weather_seg.eval import sliding_window_inference
from weather_seg.models import (
    MODEL_SPECS,
    SegmentationModelWrapper,
    build_eomt_patch_offsets,
    load_checkpoint_into_wrapper,
)
from weather_seg.train.trainer import (
    TrainConfig,
    build_lr_scheduler,
    run_training_step,
    train_b0_ablation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


eval_cli = _load_script("eval")
train_cli = _load_script("train")


def _position_logits(crop: np.ndarray) -> np.ndarray:
    """Logits that depend on the crop content, so misplaced windows change the result."""
    h, w = crop.shape[:2]
    base = crop.astype(np.float32).mean(axis=2) / 255.0
    out = np.zeros((NUM_CLASSES, h, w), dtype=np.float32)
    for c in range(NUM_CLASSES):
        out[c] = base * (c + 1) + np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    return out


def _position_logits_batch(crops: list[np.ndarray]) -> np.ndarray:
    return np.stack([_position_logits(c) for c in crops], axis=0)


@pytest.mark.parametrize(
    ("shape", "policy", "batch"),
    [
        ((64, 128, 3), "pad", 2),
        ((64, 128, 3), "pad", 3),
        ((48, 80, 3), "pad", 4),
        ((80, 48, 3), "pad", 2),
        ((48, 80, 3), "resize_short_side", 3),
        ((80, 48, 3), "resize_short_side", 8),
    ],
)
def test_batched_sliding_window_matches_single_window(
    shape: tuple[int, int, int], policy: str, batch: int
) -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    single = sliding_window_inference(
        img, _position_logits, window_size=64, stride=48, small_frame_policy=policy
    )
    batched = sliding_window_inference(
        img,
        _position_logits,
        window_size=64,
        stride=48,
        small_frame_policy=policy,
        predict_batch_logits=_position_logits_batch,
        window_batch_size=batch,
    )
    assert batched.shape == single.shape == (NUM_CLASSES, shape[0], shape[1])
    np.testing.assert_allclose(batched, single, rtol=0, atol=1e-6)


def test_batched_sliding_window_rejects_wrong_batch_shape() -> None:
    img = np.zeros((64, 128, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Batched window predictor"):
        sliding_window_inference(
            img,
            _position_logits,
            window_size=64,
            stride=48,
            predict_batch_logits=lambda crops: _position_logits(crops[0]),
            window_batch_size=2,
        )


class _RecordingSegNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, NUM_CLASSES, kernel_size=1)
        self.grad_enabled: list[bool] = []
        self.batch_sizes: list[int] = []

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        self.grad_enabled.append(torch.is_grad_enabled())
        self.batch_sizes.append(int(pixel_values.shape[0]))
        return self.conv(pixel_values)


def test_window_predictor_batches_and_runs_without_grad() -> None:
    net = _RecordingSegNet()
    wrapper = SegmentationModelWrapper(MODEL_SPECS["segformer_b0"], net)
    predictor = eval_cli.WindowPredictor(wrapper, "cpu", None, window_batch_size=3)
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(64, 160, 3), dtype=np.uint8)

    batched = sliding_window_inference(
        img,
        predictor.predict_single,
        window_size=64,
        stride=48,
        predict_batch_logits=predictor.predict_batch,
        window_batch_size=3,
    )
    assert max(net.batch_sizes) == 3
    assert not any(net.grad_enabled)

    net.batch_sizes.clear()
    single = sliding_window_inference(img, predictor.predict_single, window_size=64, stride=48)
    assert set(net.batch_sizes) == {1}
    np.testing.assert_allclose(batched, single, atol=1e-5)
    assert eval_cli.resolve_amp_dtype("auto", "cpu") is None
    assert eval_cli.resolve_amp_dtype("bf16", "cpu") is None
    assert eval_cli.amp_name(None) == "none"


def test_window_predictor_halves_batch_on_cuda_oom() -> None:
    class _OomAboveTwo(_RecordingSegNet):
        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            if pixel_values.shape[0] > 2:
                raise torch.cuda.OutOfMemoryError("simulated")
            return super().forward(pixel_values)

    wrapper = SegmentationModelWrapper(MODEL_SPECS["segformer_b0"], _OomAboveTwo())
    predictor = eval_cli.WindowPredictor(wrapper, "cpu", None, window_batch_size=4)
    crops = [np.full((8, 8, 3), v, dtype=np.uint8) for v in range(4)]
    out = predictor.predict_batch(crops)
    assert out.shape == (4, NUM_CLASSES, 8, 8)
    assert predictor.window_batch_size == 2


def test_eomt_patch_offsets_for_batches_larger_than_one() -> None:
    offsets = build_eomt_patch_offsets(3, 1024, 1024)
    assert len(offsets) == 3
    for b_idx, off in enumerate(offsets):
        assert off.tolist() == [b_idx, 0, 1024]
        assert off.dtype == torch.long
    with pytest.raises(ValueError):
        build_eomt_patch_offsets(0, 1024, 1024)


def test_eomt_wrapper_passes_one_patch_offset_per_batch_item() -> None:
    seen: dict[str, object] = {}

    class _FakeEomt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"num_labels": NUM_CLASSES})()

        def forward(self, pixel_values: torch.Tensor, patch_offsets: list[torch.Tensor]):
            seen["offsets"] = [o.tolist() for o in patch_offsets]
            return pixel_values

    class _FakeProcessor:
        def post_process_semantic_segmentation(self, outputs, target_sizes):
            return [
                torch.full(size, b_idx % NUM_CLASSES, dtype=torch.long)
                for b_idx, size in enumerate(target_sizes)
            ]

    wrapper = SegmentationModelWrapper(MODEL_SPECS["eomt_large"], _FakeEomt(), _FakeProcessor())
    logits = wrapper.predict_logits(torch.zeros(3, 3, 32, 32))
    assert seen["offsets"] == [[0, 0, 32], [1, 0, 32], [2, 0, 32]]
    assert logits.shape == (3, NUM_CLASSES, 32, 32)
    for b_idx in range(3):
        assert int(logits[b_idx].argmax(dim=0).unique().item()) == b_idx


def test_load_checkpoint_into_wrapper_accepts_trainer_formats(tmp_path: Path) -> None:
    torch.manual_seed(0)
    source = SegmentationModelWrapper(MODEL_SPECS["segformer_b0"], _RecordingSegNet())
    target = SegmentationModelWrapper(MODEL_SPECS["segformer_b0"], _RecordingSegNet())
    assert not torch.equal(source.model.conv.weight, target.model.conv.weight)

    torch.save(source.state_dict(), tmp_path / "best.pt")
    load_checkpoint_into_wrapper(target, tmp_path / "best.pt")
    assert torch.equal(source.model.conv.weight, target.model.conv.weight)

    other = SegmentationModelWrapper(MODEL_SPECS["segformer_b0"], _RecordingSegNet())
    torch.save({"model": source.model.state_dict()}, tmp_path / "inner.pt")
    load_checkpoint_into_wrapper(other, tmp_path / "inner.pt")
    assert torch.equal(source.model.conv.weight, other.model.conv.weight)

    bad = SegmentationModelWrapper(MODEL_SPECS["segformer_b0"], nn.Conv2d(3, 5, 1))
    with pytest.raises(ValueError, match="does not match"):
        load_checkpoint_into_wrapper(bad, tmp_path / "best.pt")


def _write_cityscapes_fixture(root: Path, split: str, count: int, h: int, w: int) -> None:
    (root / "images" / split).mkdir(parents=True)
    (root / "masks" / split).mkdir(parents=True)
    rng = np.random.default_rng(3)
    for i in range(count):
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        mask = rng.integers(0, NUM_CLASSES, size=(h, w), dtype=np.uint8)
        Image.fromarray(img).save(root / "images" / split / f"img_{i:03d}.png")
        Image.fromarray(mask).save(root / "masks" / split / f"img_{i:03d}.png")


def test_eval_cli_loads_checkpoint_subset_and_skips_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "cityscapes"
    _write_cityscapes_fixture(data_root, "validation", 6, 32, 64)
    trained = SegmentationModelWrapper(MODEL_SPECS["segformer_b0"], _RecordingSegNet())
    ckpt = tmp_path / "best.pt"
    torch.save(trained.state_dict(), ckpt)

    loaded: list[SegmentationModelWrapper] = []

    def fake_loader(model_key: str, device: str = "cpu", checkpoint_path=None):
        wrapper = SegmentationModelWrapper(MODEL_SPECS[model_key], _RecordingSegNet())
        loaded.append(wrapper)
        return wrapper

    monkeypatch.setattr(eval_cli, "load_segmentation_model", fake_loader)
    out = tmp_path / "out.json"
    eval_cli.main(
        [
            "--model",
            "segformer_b0",
            "--checkpoint",
            str(ckpt),
            "--dataset",
            "cityscapes",
            "--data-dir",
            str(data_root),
            "--window-size",
            "32",
            "--stride",
            "16",
            "--window-batch-size",
            "2",
            "--max-samples",
            "3",
            "--device",
            "cpu",
            "--output",
            str(out),
        ]
    )
    report = json.loads(out.read_text())
    assert report["checkpoint"] == str(ckpt)
    assert report["num_evaluated"] == 3
    assert report["num_total"] == 6
    assert report["subset_indices"] == [0, 2, 5]
    assert report["inference"]["amp"] == "none"
    assert torch.equal(loaded[0].model.conv.weight, trained.model.conv.weight)

    stamp = out.stat().st_mtime_ns
    eval_cli.main(
        [
            "--model",
            "segformer_b0",
            "--dataset",
            "cityscapes",
            "--data-dir",
            str(data_root),
            "--device",
            "cpu",
            "--skip-existing",
            "--output",
            str(out),
        ]
    )
    assert out.stat().st_mtime_ns == stamp
    assert len(loaded) == 1


def test_select_subset_indices_is_deterministic_and_spans_dataset() -> None:
    idx = eval_cli.select_subset_indices(500, 100)
    assert idx == eval_cli.select_subset_indices(500, 100)
    assert len(idx) == 100 and idx[0] == 0 and idx[-1] == 499
    assert eval_cli.select_subset_indices(500) == list(range(500))
    assert eval_cli.select_subset_indices(10, subset_indices=[7, 1]) == [7, 1]
    with pytest.raises(ValueError):
        eval_cli.select_subset_indices(10, subset_indices=[10])


class _ListBase:
    def __init__(self, samples: list[SegmentationSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> SegmentationSample:
        return self.samples[idx]


def _coord_samples(n: int, h: int, w: int) -> list[SegmentationSample]:
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    samples = []
    for i in range(n):
        img = np.stack([xx % 256, yy % 256, (xx + yy + i) % 256], axis=2).astype(np.uint8)
        mask = ((xx // 8 + yy // 8) % NUM_CLASSES).astype(np.uint8)
        samples.append(SegmentationSample(image_id=f"s{i}", image=img, mask=mask, meta={}))
    return samples


def _denorm(t: torch.Tensor) -> np.ndarray:
    from weather_seg.models import IMAGENET_MEAN, IMAGENET_STD

    arr = t.permute(1, 2, 0).numpy() * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(np.round(arr * 255.0), 0, 255).astype(np.int32)


def test_a4_teacher_and_student_crops_share_spatial_geometry() -> None:
    from weather_seg.augment import build_training_weather_pipeline

    base = _ListBase(_coord_samples(6, 48, 96))
    ds = train_cli.CropTrainDataset(
        base,
        crop_size=32,
        use_weather_aug=True,
        seed=5,
        weather_pipeline=build_training_weather_pipeline(p_weather=1.0),
    )
    flips = set()
    changed = 0
    for epoch in (1, 2):
        ds.set_epoch(epoch)
        for idx in range(len(base)):
            item = ds[idx]
            clean = _denorm(item["clean_images"])
            student = _denorm(item["student_images"])
            mask = item["masks"].numpy()
            # Coordinate channels survive weather only if geometry is unchanged; recover the
            # crop origin and flip from the mask, which weather never touches.
            sample = base[idx]
            y0, x0, cs, flipped = ds.geometry(idx, 48, 96)
            flips.add(flipped)
            exp_mask = sample.mask[y0 : y0 + cs, x0 : x0 + cs]
            exp_clean = sample.image[y0 : y0 + cs, x0 : x0 + cs].astype(np.int32)
            if flipped:
                exp_mask = exp_mask[:, ::-1]
                exp_clean = exp_clean[:, ::-1]
            np.testing.assert_array_equal(mask, exp_mask)
            np.testing.assert_array_equal(clean, exp_clean)
            changed += int(not np.array_equal(student, clean))
            # Same geometry check through coordinates: the clean teacher view must be the
            # source image at the crop the mask came from, including the flip.
    assert flips == {True, False}
    assert changed > 0

    # With an identity "weather" transform the student view must equal the teacher view
    # exactly, which fails if the student crop or flip were drawn independently.
    identity = train_cli.CropTrainDataset(
        base,
        crop_size=32,
        use_weather_aug=True,
        seed=5,
        weather_pipeline=lambda image: {"image": image},
    )
    for idx in range(len(base)):
        item = identity[idx]
        assert torch.equal(item["clean_images"], item["student_images"])


def test_a4_weather_pipeline_has_no_spatial_transforms() -> None:
    import albumentations as A

    from weather_seg.augment import build_training_weather_pipeline

    spatial = (A.DualTransform,) if hasattr(A, "DualTransform") else ()
    pipe = build_training_weather_pipeline(p_weather=1.0)
    names: list[str] = []

    def walk(node) -> None:
        for t in getattr(node, "transforms", []):
            names.append(type(t).__name__)
            walk(t)

    walk(pipe)
    assert names
    forbidden = {"HorizontalFlip", "RandomCrop", "ShiftScaleRotate", "Affine", "Rotate"}
    assert not forbidden.intersection(names)
    assert spatial


def test_crop_dataset_is_deterministic_per_epoch_and_index() -> None:
    base = _ListBase(_coord_samples(3, 48, 96))
    a = train_cli.CropTrainDataset(base, crop_size=32, use_weather_aug=False, seed=1)
    b = train_cli.CropTrainDataset(base, crop_size=32, use_weather_aug=False, seed=1)
    a.set_epoch(3)
    b.set_epoch(3)
    for idx in range(3):
        assert torch.equal(a[idx]["clean_images"], b[idx]["clean_images"])
        assert torch.equal(a[idx]["clean_images"], a[idx]["student_images"])


def test_cosine_warmup_scheduler_and_resume(tmp_path: Path) -> None:
    model = nn.Conv2d(3, NUM_CLASSES, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0)
    sched = build_lr_scheduler(opt, "cosine", total_steps=100, warmup_steps=10)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[9]
    assert lrs[9] == pytest.approx(1.0)
    assert lrs[-1] < 0.01

    class _TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, NUM_CLASSES, 1)

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.conv(pixel_values)

    class _DS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            g = torch.Generator().manual_seed(idx)
            x = torch.randn(3, 8, 8, generator=g)
            return {"clean_images": x, "student_images": x, "masks": torch.zeros(8, 8).long()}

    out = tmp_path / "run"
    loader = torch.utils.data.DataLoader(_DS(), batch_size=2)
    dev_scores = iter([10.0, 20.0, 15.0])
    cfg = TrainConfig(
        ablation="no_aug",
        epochs=2,
        amp_dtype="none",
        lr_schedule="cosine",
        output_dir=str(out),
    )
    train_b0_ablation(
        _TinyNet(), loader, cfg, eval_fn=lambda _m: {"miou": next(dev_scores)}, device="cpu"
    )
    assert (out / "trainer_state.pt").is_file()
    assert (out / "train_metrics.json").is_file()
    best_before = torch.load(out / "best.pt", weights_only=True)

    cfg3 = TrainConfig(
        ablation="no_aug",
        epochs=3,
        amp_dtype="none",
        lr_schedule="cosine",
        output_dir=str(out),
    )
    summary = train_b0_ablation(
        _TinyNet(),
        loader,
        cfg3,
        eval_fn=lambda _m: {"miou": next(dev_scores)},
        device="cpu",
        resume=True,
    )
    assert [h["epoch"] for h in summary["history"]] == [1, 2, 3]
    assert summary["best_dev_miou"] == 20.0
    best_after = torch.load(out / "best.pt", weights_only=True)
    for key in best_before:
        assert torch.equal(best_before[key], best_after[key])


def test_training_writes_best_checkpoint_without_dev_eval(tmp_path: Path) -> None:
    class _DS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            x = torch.zeros(3, 8, 8)
            return {"clean_images": x, "student_images": x, "masks": torch.zeros(8, 8).long()}

    class _Wrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(3, NUM_CLASSES, 1))

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.net(pixel_values)

    teacher = _Wrap()
    cfg = TrainConfig(
        ablation="weather_aug_distill",
        epochs=1,
        amp_dtype="none",
        output_dir=str(tmp_path / "a4"),
    )
    train_b0_ablation(
        _Wrap(), torch.utils.data.DataLoader(_DS(), batch_size=2), cfg, teacher=teacher
    )
    assert (tmp_path / "a4" / "best.pt").is_file()


def test_distillation_step_with_inference_mode_teacher_backpropagates() -> None:
    student = nn.Conv2d(3, NUM_CLASSES, 1)
    teacher = nn.Conv2d(3, NUM_CLASSES, 1)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    x = torch.randn(2, 3, 8, 8)
    batch = {"clean_images": x, "student_images": x + 0.1, "masks": torch.ones(2, 8, 8).long()}
    cfg = TrainConfig(ablation="weather_aug_distill", amp_dtype="none")
    stats = run_training_step(student, batch, opt, cfg, teacher=teacher)
    assert stats["kl_loss"] >= 0.0

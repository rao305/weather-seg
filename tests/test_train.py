"""Unit tests for distillation loss math and B0 ablation training steps."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from weather_seg.data import IGNORE_INDEX, NUM_CLASSES
from weather_seg.train import (
    TrainConfig,
    compute_distillation_loss,
    run_training_step,
    train_b0_ablation,
)


class _TinySegNet(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DummyBatchDataset(Dataset[dict[str, torch.Tensor]]):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(idx + 1)
        clean = torch.randn(3, 16, 16, generator=g)
        noisy = clean + 0.1 * torch.randn(3, 16, 16, generator=g)
        mask = torch.zeros(16, 16, dtype=torch.long)
        mask[:4, :] = IGNORE_INDEX
        mask[8:, :] = 1
        return {"clean_images": clean, "student_images": noisy, "masks": mask}


def test_distillation_loss_zero_kl_when_student_matches_teacher() -> None:
    logits = torch.randn(2, NUM_CLASSES, 8, 8, requires_grad=True)
    targets = torch.randint(0, NUM_CLASSES, (2, 8, 8))
    targets[:, :2, :] = IGNORE_INDEX

    loss, stats = compute_distillation_loss(
        student_logits=logits,
        teacher_logits=logits.detach().clone(),
        targets=targets,
        alpha_distill=0.5,
        temperature=2.0,
    )
    assert stats["kl_loss"] == pytest.approx(0.0, abs=1e-5)
    assert stats["ce_loss"] > 0.0
    loss.backward()
    assert logits.grad is not None


def test_train_b0_ablation_runs_distillation_and_saves_checkpoints(tmp_path: Path) -> None:
    student = _TinySegNet()
    teacher = _TinySegNet()
    teacher_before = [p.detach().clone() for p in teacher.parameters()]

    loader = DataLoader(_DummyBatchDataset(), batch_size=2, shuffle=False)
    cfg = TrainConfig(
        ablation="weather_aug_distill",
        epochs=2,
        batch_size=2,
        learning_rate=1e-3,
        amp_dtype="none",
        output_dir=str(tmp_path / "a4_run"),
        seed=7,
    )
    summary = train_b0_ablation(
        student=student,
        train_loader=loader,
        config=cfg,
        teacher=teacher,
        eval_fn=lambda _m: {"miou": 42.5},
        device="cpu",
    )

    assert summary["best_dev_miou"] == 42.5
    assert (tmp_path / "a4_run" / "best.pt").is_file()
    assert (tmp_path / "a4_run" / "last.pt").is_file()
    assert (tmp_path / "a4_run" / "history.json").is_file()
    assert summary["history"][0]["train_kl_loss"] >= 0.0
    for before, after in zip(teacher_before, teacher.parameters(), strict=True):
        assert torch.equal(before, after)


def test_run_training_step_no_aug_sets_zero_kl() -> None:
    student = _TinySegNet()
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    batch = next(iter(DataLoader(_DummyBatchDataset(), batch_size=2)))
    cfg = TrainConfig(ablation="no_aug", amp_dtype="none")
    stats = run_training_step(student=student, batch=batch, optimizer=opt, config=cfg)
    assert stats["kl_loss"] == 0.0
    assert stats["ce_loss"] > 0.0


import pytest  # noqa: E402

"""SegFormer-B0 fine-tuning and clean-to-weather KL distillation trainer (A2, A3, A4)."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from weather_seg.data.cityscapes import IGNORE_INDEX

AblationMode = Literal["no_aug", "weather_aug", "weather_aug_distill"]


@dataclass
class TrainConfig:
    """Configuration for fine-tuning SegFormer-B0 ablations."""

    ablation: AblationMode = "weather_aug_distill"
    epochs: int = 20
    batch_size: int = 4
    learning_rate: float = 6e-5
    weight_decay: float = 1e-2
    alpha_distill: float = 0.5
    temperature: float = 2.0
    grad_clip_norm: float = 1.0
    amp_dtype: Literal["bf16", "fp16", "none"] = "bf16"
    seed: int = 42
    output_dir: str = "checkpoints/run"
    crop_size: int = 1024


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    targets: torch.Tensor,
    alpha_distill: float = 0.5,
    temperature: float = 2.0,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute supervised CE loss plus optional masked KL logit distillation loss.

    When teacher_logits is provided, KL divergence is computed over non-ignore
    pixels with temperature scaling T^2 so teacher gradients stay comparable to CE.
    """
    if student_logits.ndim != 4:
        raise ValueError(f"Expected 4D student_logits [B, C, H, W], got {student_logits.shape}")
    if targets.ndim != 3:
        raise ValueError(f"Expected 3D targets [B, H, W], got {targets.shape}")

    ce_loss = F.cross_entropy(student_logits, targets.long(), ignore_index=ignore_index)

    if teacher_logits is None or alpha_distill <= 0.0:
        return ce_loss, {
            "loss": float(ce_loss.detach().item()),
            "ce_loss": float(ce_loss.detach().item()),
            "kl_loss": 0.0,
        }

    if teacher_logits.shape != student_logits.shape:
        teacher_logits = F.interpolate(
            teacher_logits,
            size=student_logits.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    t = float(temperature)
    log_p_student = F.log_softmax(student_logits / t, dim=1)
    p_teacher = F.softmax(teacher_logits.detach() / t, dim=1)
    kl_map = F.kl_div(log_p_student, p_teacher, reduction="none").sum(dim=1) * (t * t)

    valid_mask = targets != ignore_index
    valid_count = valid_mask.sum()
    if valid_count > 0:
        kl_loss = kl_map[valid_mask].mean()
    else:
        kl_loss = torch.zeros((), device=student_logits.device, dtype=student_logits.dtype)

    total_loss = (1.0 - alpha_distill) * ce_loss + alpha_distill * kl_loss
    return total_loss, {
        "loss": float(total_loss.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
    }


def _resolve_amp_dtype(amp_dtype: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or amp_dtype == "none":
        return None
    if amp_dtype == "bf16":
        return torch.bfloat16
    if amp_dtype == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype: {amp_dtype}")


def run_training_step(
    student: nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    teacher: nn.Module | None = None,
    scaler: torch.amp.GradScaler | None = None,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Execute one forward/backward/optimizer step for A2, A3, or A4.

    Expected batch keys:
      - clean_images: [B, 3, H, W] normalized float32 tensor
      - student_images: [B, 3, H, W] normalized float32 tensor (equals clean_images for A2,
        weather-augmented for A3/A4)
      - masks: [B, H, W] int64 trainIds with IGNORE_INDEX=255
    """
    dev = device or next(student.parameters()).device
    student_images = batch["student_images"].to(dev, non_blocking=True)
    clean_images = batch.get("clean_images", student_images).to(dev, non_blocking=True)
    masks = batch["masks"].to(dev, non_blocking=True)

    use_distill = config.ablation == "weather_aug_distill" and teacher is not None
    amp_dtype = _resolve_amp_dtype(config.amp_dtype, dev)

    optimizer.zero_grad(set_to_none=True)

    teacher_logits: torch.Tensor | None = None
    if use_distill:
        teacher.eval()
        with (
            torch.no_grad(),
            torch.amp.autocast(
                device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ),
        ):
            teacher_logits = teacher(clean_images)

    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        student_logits = student(student_images)
        loss, stats = compute_distillation_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            targets=masks,
            alpha_distill=config.alpha_distill if use_distill else 0.0,
            temperature=config.temperature,
        )

    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
        if config.grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(student.parameters(), config.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if config.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(student.parameters(), config.grad_clip_norm)
        optimizer.step()

    return stats


def train_b0_ablation(
    student: nn.Module,
    train_loader: DataLoader[dict[str, torch.Tensor]],
    config: TrainConfig,
    teacher: nn.Module | None = None,
    eval_fn: Any | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run full fine-tuning / distillation loop with checkpointing and JSON history."""
    seed_everything(config.seed)
    dev = torch.device(device)
    student.to(dev)
    if teacher is not None:
        teacher.to(dev)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8"
    )

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    total_steps = max(1, config.epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=0.9)
    scaler = torch.amp.GradScaler(
        device=dev.type,
        enabled=(dev.type == "cuda" and config.amp_dtype == "fp16"),
    )

    history: list[dict[str, Any]] = []
    best_dev_miou = -1.0

    for epoch in range(1, config.epochs + 1):
        student.train()
        epoch_losses: list[float] = []
        epoch_ce: list[float] = []
        epoch_kl: list[float] = []

        for batch in train_loader:
            stats = run_training_step(
                student=student,
                batch=batch,
                optimizer=optimizer,
                config=config,
                teacher=teacher,
                scaler=scaler,
                device=dev,
            )
            scheduler.step()
            epoch_losses.append(stats["loss"])
            epoch_ce.append(stats["ce_loss"])
            epoch_kl.append(stats["kl_loss"])

        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            "train_ce_loss": float(np.mean(epoch_ce)) if epoch_ce else 0.0,
            "train_kl_loss": float(np.mean(epoch_kl)) if epoch_kl else 0.0,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }

        if eval_fn is not None:
            student.eval()
            dev_metrics = eval_fn(student)
            record["dev_metrics"] = dev_metrics
            dev_miou = float(dev_metrics.get("miou", 0.0))
            if dev_miou > best_dev_miou:
                best_dev_miou = dev_miou
                torch.save(student.state_dict(), out_dir / "best.pt")

        torch.save(student.state_dict(), out_dir / "last.pt")
        history.append(record)

    summary = {
        "ablation": config.ablation,
        "epochs": config.epochs,
        "best_dev_miou": best_dev_miou if best_dev_miou >= 0 else None,
        "history": history,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

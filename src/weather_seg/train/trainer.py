"""SegFormer-B0 fine-tuning and clean-to-weather KL distillation trainer (A2, A3, A4)."""

from __future__ import annotations

import json
import math
import random
import time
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
    lr_schedule: Literal["poly", "cosine"] = "poly"
    warmup_ratio: float = 0.05
    dev_eval_every: int = 1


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
            torch.inference_mode(),
            torch.amp.autocast(
                device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ),
        ):
            teacher_logits = teacher(clean_images)
        # Inference-mode tensors cannot be saved for backward; clone to a normal tensor.
        teacher_logits = teacher_logits.clone()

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


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    schedule: str,
    total_steps: int,
    warmup_steps: int = 0,
) -> torch.optim.lr_scheduler.LambdaLR | torch.optim.lr_scheduler.PolynomialLR:
    """Polynomial decay (SegFormer default) or linear warmup followed by cosine decay."""
    total_steps = max(1, total_steps)
    if schedule == "poly":
        return torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=0.9)
    if schedule != "cosine":
        raise ValueError(f"Unsupported lr_schedule: {schedule}")
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_b0_ablation(
    student: nn.Module,
    train_loader: DataLoader[dict[str, torch.Tensor]],
    config: TrainConfig,
    teacher: nn.Module | None = None,
    eval_fn: Any | None = None,
    device: str = "cpu",
    resume: bool = False,
) -> dict[str, Any]:
    """Run full fine-tuning / distillation loop with checkpointing and JSON history.

    best.pt holds the weights with the highest dev mIoU (or the final weights when no
    eval_fn is given), last.pt the latest weights, and trainer_state.pt the optimizer,
    scheduler, and epoch needed to resume an interrupted run with resume=True.
    """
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
    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, config.epochs * steps_per_epoch)
    scheduler = build_lr_scheduler(
        optimizer,
        config.lr_schedule,
        total_steps,
        warmup_steps=int(round(config.warmup_ratio * total_steps)),
    )
    scaler = torch.amp.GradScaler(
        device=dev.type,
        enabled=(dev.type == "cuda" and config.amp_dtype == "fp16"),
    )

    history: list[dict[str, Any]] = []
    best_dev_miou = -1.0
    start_epoch = 1
    elapsed_before = 0.0
    state_path = out_dir / "trainer_state.pt"
    if resume and state_path.is_file():
        state = torch.load(state_path, map_location=dev, weights_only=False)
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = list(state["history"])
        best_dev_miou = float(state["best_dev_miou"])
        elapsed_before = float(state.get("elapsed_seconds", 0.0))
        start_epoch = int(state["epoch"]) + 1
        print(f"Resuming from epoch {start_epoch} ({state_path})")

    run_start = time.perf_counter()

    for epoch in range(start_epoch, config.epochs + 1):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        student.train()
        epoch_losses: list[float] = []
        epoch_ce: list[float] = []
        epoch_kl: list[float] = []
        epoch_start = time.perf_counter()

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
            "epoch_seconds": round(time.perf_counter() - epoch_start, 2),
        }

        if eval_fn is not None and (
            epoch % max(1, config.dev_eval_every) == 0 or epoch == config.epochs
        ):
            student.eval()
            dev_metrics = eval_fn(student)
            record["dev_metrics"] = dev_metrics
            dev_miou = float(dev_metrics.get("miou", 0.0))
            if dev_miou > best_dev_miou:
                best_dev_miou = dev_miou
                torch.save(student.state_dict(), out_dir / "best.pt")

        torch.save(student.state_dict(), out_dir / "last.pt")
        history.append(record)
        torch.save(
            {
                "epoch": epoch,
                "model": student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best_dev_miou": best_dev_miou,
                "elapsed_seconds": elapsed_before + time.perf_counter() - run_start,
            },
            state_path,
        )
        print(
            f"epoch {epoch}/{config.epochs} loss={record['train_loss']:.4f} "
            f"lr={record['lr']:.3e} time={record['epoch_seconds']:.1f}s"
            + (f" dev_miou={record['dev_metrics']['miou']:.2f}" if "dev_metrics" in record else "")
        )

    if not (out_dir / "best.pt").is_file():
        torch.save(student.state_dict(), out_dir / "best.pt")

    summary = {
        "ablation": config.ablation,
        "epochs": config.epochs,
        "best_dev_miou": best_dev_miou if best_dev_miou >= 0 else None,
        "best_checkpoint": str(out_dir / "best.pt"),
        "elapsed_seconds": round(elapsed_before + time.perf_counter() - run_start, 2),
        "config": asdict(config),
        "history": history,
    }
    payload = json.dumps(summary, indent=2) + "\n"
    (out_dir / "history.json").write_text(payload, encoding="utf-8")
    (out_dir / "train_metrics.json").write_text(payload, encoding="utf-8")
    return summary

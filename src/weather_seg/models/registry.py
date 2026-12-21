"""Unified 1024x1024 wrappers for SegFormer-B0/B5, Mask2Former Swin-L, and EoMT-Large."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a supported Cityscapes semantic segmentation checkpoint."""

    key: str
    hf_id: str
    family: str  # "segformer" | "mask2former" | "eomt"
    input_size: int = 1024
    expected_params: int = 0


MODEL_SPECS: dict[str, ModelSpec] = {
    "segformer_b0": ModelSpec(
        key="segformer_b0",
        hf_id="nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
        family="segformer",
        input_size=1024,
        expected_params=3_719_540,
    ),
    "segformer_b5": ModelSpec(
        key="segformer_b5",
        hf_id="nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
        family="segformer",
        input_size=1024,
        expected_params=84_609_492,
    ),
    "mask2former_swin_l": ModelSpec(
        key="mask2former_swin_l",
        hf_id="facebook/mask2former-swin-large-cityscapes-semantic",
        family="mask2former",
        input_size=1024,
        expected_params=215_952_796,
    ),
    "eomt_large": ModelSpec(
        key="eomt_large",
        hf_id="tue-mps/cityscapes_semantic_eomt_large_1024",
        family="eomt",
        input_size=1024,
        expected_params=319_032_364,
    ),
}


def normalize_rgb_to_tensor(
    image: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Convert an HxWx3 uint8 RGB image to a normalized 1x3xHxW float32 tensor."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    arr = arr / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - mean_arr) / std_arr
    chw = np.transpose(norm, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0)


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters())


def build_eomt_patch_offsets(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> list[torch.Tensor]:
    """Build EoMT patch_offsets for a batch of equally sized windows.

    Each 1024x1024 window is fed directly, so it is a single patch covering the whole
    window along its long side. Offsets are ordered by batch index, one per image, which
    matches how EoMT's semantic post-processing groups patches when batch_size > 1.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    long_side = max(int(height), int(width))
    return [
        torch.tensor([b_idx, 0, long_side], device=device, dtype=torch.long)
        for b_idx in range(batch_size)
    ]


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Return the tensor state dict from a raw or wrapped training checkpoint."""
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            inner = checkpoint.get(key)
            if (
                isinstance(inner, dict)
                and inner
                and all(isinstance(v, torch.Tensor) for v in inner.values())
            ):
                return inner
        if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint
    raise ValueError("Checkpoint does not contain a tensor state dict")


def load_checkpoint_into_wrapper(
    wrapper: SegmentationModelWrapper,
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> None:
    """Load fine-tuned weights saved by the trainer into a loaded model wrapper.

    Accepts the wrapper state dict written by train_b0_ablation (keys prefixed with
    "model."), a bare inner-model state dict, or a dict wrapping either one.
    """
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    state = extract_state_dict(checkpoint)
    wrapper_keys = set(wrapper.state_dict())
    if set(state) <= wrapper_keys:
        wrapper.load_state_dict(state, strict=True)
        return
    inner_keys = set(wrapper.model.state_dict())
    if set(state) <= inner_keys:
        wrapper.model.load_state_dict(state, strict=True)
        return
    missing = sorted(wrapper_keys - set(state))[:5]
    unexpected = sorted(set(state) - wrapper_keys)[:5]
    raise ValueError(
        f"Checkpoint {checkpoint_path} does not match {wrapper.spec.key}; "
        f"missing keys like {missing}, unexpected keys like {unexpected}"
    )


class SegmentationModelWrapper(nn.Module):
    """Unified semantic segmentation wrapper returning [B, 19, H, W] logits.

    Explicitly enforces 1024x1024 input handling for SegFormer (overriding the
    512 default in its HF preprocessor config) and uses semantic post-processing
    for Mask2Former and EoMT (never panoptic).
    """

    def __init__(
        self,
        spec: ModelSpec,
        model: nn.Module,
        processor: Any | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.model = model
        self.processor = processor

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.predict_logits(pixel_values)

    def predict_logits(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Run forward pass and return [B, C, H, W] float32 logits aligned to input H, W."""
        if pixel_values.ndim != 4 or pixel_values.shape[1] != 3:
            raise ValueError(
                f"Expected pixel_values of shape [B, 3, H, W], got {tuple(pixel_values.shape)}"
            )
        target_h, target_w = int(pixel_values.shape[2]), int(pixel_values.shape[3])

        if self.spec.family == "segformer":
            outputs = self.model(pixel_values=pixel_values)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            if logits.shape[-2:] != (target_h, target_w):
                logits = F.interpolate(
                    logits,
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                )
            return logits

        if self.spec.family in {"mask2former", "eomt"}:
            if self.spec.family == "eomt":
                # EoMT's semantic post-processing stitches patches back together using
                # patch_offsets, which the processor records during preprocessing. The
                # 1024x1024 window is fed directly, so it is a single patch covering the
                # whole window along its long side.
                patch_offsets = build_eomt_patch_offsets(
                    int(pixel_values.shape[0]),
                    target_h,
                    target_w,
                    device=pixel_values.device,
                )
                outputs = self.model(pixel_values=pixel_values, patch_offsets=patch_offsets)
            else:
                outputs = self.model(pixel_values=pixel_values)
            if self.processor is None:
                raise RuntimeError(
                    f"Model family '{self.spec.family}' requires an image processor for "
                    "post_process_semantic_segmentation"
                )
            batch_size = pixel_values.shape[0]
            seg_maps = self.processor.post_process_semantic_segmentation(
                outputs,
                target_sizes=[(target_h, target_w)] * batch_size,
            )
            num_classes = int(getattr(self.model.config, "num_labels", 19))
            logits = torch.full(
                (batch_size, num_classes, target_h, target_w),
                -10.0,
                device=pixel_values.device,
                dtype=torch.float32,
            )
            for b_idx, seg_map in enumerate(seg_maps):
                seg_tensor = seg_map.to(device=pixel_values.device, dtype=torch.long)
                valid = (seg_tensor >= 0) & (seg_tensor < num_classes)
                safe_idx = torch.where(valid, seg_tensor, torch.zeros_like(seg_tensor))
                one_hot = F.one_hot(safe_idx, num_classes=num_classes).permute(2, 0, 1).float()
                logits[b_idx] = torch.where(valid.unsqueeze(0), one_hot * 10.0, logits[b_idx])
            return logits

        raise ValueError(f"Unsupported model family: {self.spec.family}")


def load_segmentation_model(
    model_key: str,
    checkpoint_path: str | None = None,
    device: str = "cpu",
) -> SegmentationModelWrapper:
    """Load one of the registered Cityscapes segmentation models via transformers."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model_key '{model_key}'; expected one of {tuple(MODEL_SPECS)}")
    spec = MODEL_SPECS[model_key]
    source = checkpoint_path or spec.hf_id

    try:
        import transformers
    except ImportError as exc:
        raise ImportError(
            "transformers is required to load pretrained models; install with pip install -e '.[train]'"
        ) from exc

    if spec.family == "segformer":
        model = transformers.SegformerForSemanticSegmentation.from_pretrained(source)
        processor = transformers.SegformerImageProcessor.from_pretrained(
            spec.hf_id,
            do_resize=False,
            size={"height": spec.input_size, "width": spec.input_size},
        )
    elif spec.family == "mask2former":
        model = transformers.Mask2FormerForUniversalSegmentation.from_pretrained(source)
        processor = transformers.Mask2FormerImageProcessor.from_pretrained(spec.hf_id)
    elif spec.family == "eomt":
        eomt_cls = getattr(transformers, "EomtForUniversalSegmentation", None)
        if eomt_cls is None:
            raise ImportError(
                "EomtForUniversalSegmentation is not available in the installed transformers "
                f"version ({transformers.__version__}); upgrade to transformers>=4.53.0."
            )
        model = eomt_cls.from_pretrained(source)
        processor = transformers.AutoImageProcessor.from_pretrained(spec.hf_id)
    else:
        raise ValueError(f"Unsupported model family: {spec.family}")

    model.to(device)
    model.eval()
    return SegmentationModelWrapper(spec=spec, model=model, processor=processor)

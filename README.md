# weather-seg

Weather-hardened drivable-area semantic segmentation comparing a 3.7M-parameter SegFormer-B0 student against large open-source Cityscapes segmentation models (85M–319M parameters) on clean Cityscapes, a held-out synthetic weather severity sweep, and zero-shot real US driving scenes from BDD100K 10K.

## Overview

Large segmentation backbones lead on clean daytime benchmarks, but real-time perception stacks on constrained hardware need low latency and graceful degradation under fog, night, rain, snow, and glare. This repository:

1. Fine-tunes `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (~3.7M params) on Cityscapes with realistic adverse-weather augmentation and clean-to-weather logit distillation from a frozen `SegFormer-B5` teacher.
2. Runs four ablations (`A1` released B0, `A2` fine-tuned without weather aug, `A3` fine-tuned with weather aug, `A4` weather aug + B5 distillation) alongside three large open-source baselines (`SegFormer-B5`, `Mask2Former Swin-L`, `EoMT-Large`) under a single frozen 1024×1024 evaluation protocol.
3. Evaluates on clean Cityscapes val, a seeded synthetic weather severity sweep (fog, night, rain, snow, glare at severities 1, 3, 5), and zero-shot BDD100K 10K val (overall plus deterministic low-light/night vs. daytime luminance slices).
4. Exports the hardened B0 student to ONNX (FP32, FP16, static INT8 QDQ) and benchmarks batch-1 GPU and CPU latency with parity checks.

## Evaluation Protocol

All metrics, splits, inference settings, and pass/fail gates (G0–G10) are frozen in [`docs/protocol.md`](docs/protocol.md).

- **Primary drivable-area metric**: `road` IoU (Cityscapes `trainId 0`).
- **Secondary drivable-area metric**: merged `road + sidewalk` IoU (`trainIds 0 + 1`), reported alongside overall 19-class `mIoU`.

## Repository Layout

```text
src/weather_seg/
  data/       # Cityscapes (labelIds -> trainIds), BDD100K 10K, optional ACDC hook
  augment/    # Albumentations adverse-weather training & severity-sweep pipeline
  models/     # Unified 1024x1024 wrappers for SegFormer-B0/B5, Mask2Former, EoMT
  eval/       # Sliding-window inference, confusion-matrix metrics, gate checks
  train/      # Fine-tuning and clean-to-weather KL distillation trainer
  export/     # ONNX FP32/FP16/INT8 export, parity check, and latency benchmarking
scripts/
  train.py, eval.py, export_onnx.py, bench_latency.py
  runpod/     # Reproducible RunPod pod/volume control, data download, and day scripts
docs/
  protocol.md # Frozen evaluation protocol and gates G0-G10
tests/        # Fast CPU unit tests (no dataset downloads or GPU required)
```

## Local Development

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev,augment]"
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format --check src tests scripts
.venv/bin/pytest
```

For GPU training and benchmarking on RunPod, see `scripts/runpod/` (all control commands default to `--dry-run` unless `--execute` is explicitly passed).

# WeatherSeg-B0

Weather-hardened drivable-area segmentation: a 3.7M-parameter SegFormer-B0 trained to keep segmenting roads in fog, darkness, rain, snow, and glare.

Semantic segmentation models trained on clean daytime driving data can fail badly when the weather or lighting changes. On the severe-fog frame below, the released SegFormer-B0 labels the whole road as a car. **WeatherSeg-B0** starts from the same 3.72M-parameter backbone and fine-tunes it on Cityscapes with synthetic adverse-weather augmentation and clean-to-weather logit distillation from a frozen SegFormer-B5 teacher. It is then exported to ONNX for edge inference.

**Strongest verified result.** On a 1,500-frame synthetic weather sweep (Cityscapes val, 5 conditions x 3 severities, a fixed 100-image subset per cell), WeatherSeg-B0 scores **59.79% mean mIoU / 92.02% mean road IoU**. The released SegFormer-B0 baseline (A1, same 3.72M parameters) scores 49.13% / 71.51%, so the gain is **+10.66 mIoU / +20.51 road IoU**. WeatherSeg-B0 is also ahead of the 23x larger SegFormer-B5 (84.6M; 59.15% / 85.15%) and ahead of the 58x larger Mask2Former Swin-L on road IoU (215.5M; 87.00%). On real, unseen US night frames (zero-shot BDD100K, darkest 20% of val), it improves over A1 by **+4.98 mIoU / +5.69 road IoU**. Exported as dynamic INT8 ONNX (7.54 MB), it runs a full 1024x2048 frame **3.08x faster** than PyTorch FP32 on a 4-thread CPU, with a -0.051 mIoU change on BDD100K.

Scope: the weather sweep uses synthetic corruptions, not real weather. On real BDD100K frames overall, the large models stay well ahead (see [Limitations](#limitations-and-honest-findings)).

[Visual Showcase](#visual-showcase) · [How It Works](#how-it-works) · [Results](#results) · [Reproduce Locally](#reproduce-locally) · [Explore the Code](#explore-the-code) · [Project Status](#project-status) · [Protocol](docs/protocol.md)

## Visual showcase

![Ground Truth, baseline SegFormer-B0 (A1), and WeatherSeg-B0 predictions side by side on a severe-fog Cityscapes frame and a real BDD100K night frame, with per-frame road IoU and mIoU](docs/figures/showcase_before_after.jpg)

*Failure and recovery, same architecture and same frames.* **Top:** Cityscapes val scene 27 with synthetic severity-5 fog applied to a real German dashcam frame. Baseline A1 labels the road as car (blue) and scores 0.0% road IoU; WeatherSeg-B0 scores 98.3%. **Bottom:** BDD100K val frame 291, an unedited real US night frame the model never saw in training. A1 breaks the road into sidewalk and background patches (20.1% road IoU); WeatherSeg-B0 recovers most of it (77.2%).

![Human-labeled ground truth next to the WeatherSeg-B0 prediction on a severe-glare Cityscapes frame and a real BDD100K night frame, with per-frame IoU](docs/figures/showcase_gt_fidelity.jpg)

*Ground truth vs WeatherSeg-B0.* **Top:** Cityscapes val scene 110 with synthetic severity-5 lens glare; WeatherSeg-B0 reaches 98.4% road IoU and 65.4% mIoU. **Bottom:** BDD100K val frame 231, an unedited real US night frame; WeatherSeg-B0 reaches 87.9% road IoU, +22.3 over A1 (65.6%). Per-frame numbers come from [`viewer/assets/samples/manifest.json`](viewer/assets/samples/manifest.json). These are single frames chosen to illustrate behaviour, not averages; dataset-level numbers are in [Results](#results).

More frames, including daytime BDD100K cases where WeatherSeg-B0 does worse than A1, are in the static viewer at [`viewer/index.html`](viewer/index.html). It is an offline page over pre-rendered frames, not live model inference. See [Reproduce locally](#quick-smoke-test) to open it.

## How it works

```mermaid
flowchart TB
    subgraph TR["Training: clean-to-weather distillation"]
        direction LR
        A["Clean Cityscapes crop<br/>1024x1024"]
        B["Synthetic weather<br/>fog, night, rain,<br/>snow, glare"]
        T["Frozen SegFormer-B5 teacher<br/>84.6M, clean crop"]
        S["WeatherSeg-B0 student<br/>3.72M, corrupted crop"]
        L["Loss = 0.5 x CE + 0.5 x T^2 x KL<br/>T = 2.0"]
        Y["Ground-truth labels"]
        A --> B
        A --> T
        B --> S
        T -- "teacher logits" --> L
        S -- "student logits" --> L
        Y --> L
    end
    L --> W["Trained WeatherSeg-B0"]
    subgraph EV["Evaluation: 1024x1024 sliding window, stride 768"]
        direction LR
        C["Clean Cityscapes val<br/>500 images"]
        D["Synthetic weather sweep<br/>n=100, 1,500 frames"]
        R["Zero-shot BDD100K val<br/>1,000 images"]
    end
    W --> EV
    W --> O["ONNX export: FP32, FP16 7.31 MB,<br/>dynamic INT8 MatMul/Gemm 7.54 MB"]
```

1. **Synthetic adverse weather for training and testing.** Training applies one of fog, night darkening, rain, snow, or glare to a Cityscapes crop with probability 0.8, plus optional motion or defocus blur, ([src/weather_seg/augment/weather.py](src/weather_seg/augment/weather.py)). The held-out sweep generates the same five conditions at severities 1, 3, and 5 from Cityscapes val with a fixed seed, cached as lossless PNGs so every model sees identical pixels ([src/weather_seg/augment/sweep_cache.py](src/weather_seg/augment/sweep_cache.py)). Cityscapes train is split into 2,675 training images and 300 weather-dev images for checkpoint selection; val and BDD100K are never used for training or tuning.
2. **Clean-to-weather distillation.** For each training crop, the frozen B5 teacher predicts on the clean image and the B0 student predicts on its corrupted version. The loss is `(1 - α) · CE + α · T² · KL` with `α = 0.5` and `T = 2.0`, so the small model is pushed toward the large model's clean-image predictions ([src/weather_seg/train/trainer.py](src/weather_seg/train/trainer.py)). Training uses AdamW, lr 6e-5, poly schedule with 5% warmup, bf16, 1024x1024 crops, and 20 epochs. Trade-off: distillation adds little on top of weather augmentation alone (+0.13 sweep mean mIoU over A3).
3. **Controlled ablation.** A1 (released B0), A2 (fine-tuned without weather augmentation), A3 (with weather augmentation), and A4 (A3 + distillation, named WeatherSeg-B0) share one training and evaluation setup, which separates the effect of extra fine-tuning from the effect of weather hardening.
4. **One inference protocol for all seven models.** Every model runs 1024x1024 sliding windows with stride 768, and overlapping logits are averaged before argmax; no test-time augmentation ([src/weather_seg/eval/sliding_window.py](src/weather_seg/eval/sliding_window.py), [src/weather_seg/models/registry.py](src/weather_seg/models/registry.py)).
5. **ONNX export with dynamic INT8.** The first INT8 candidate, static QDQ quantization, collapsed on dark frames because attention MatMuls used activation ranges calibrated on brighter images. The exported INT8 model instead dynamically quantizes MatMul and Gemm weights (QInt8, per-channel) and leaves activations and convolutions in FP32 ([src/weather_seg/export/onnx_export.py](src/weather_seg/export/onnx_export.py)).

## Results

All values are percentages unless noted. Road IoU is Cityscapes trainId 0; mIoU is the mean over 19 classes. **Reproduced** rows are released open-source checkpoints evaluated as-is. **Trained here** rows are SegFormer-B0 models fine-tuned in this repository. Every model uses the same sliding-window protocol. Source data: [`viewer/data/results.json`](viewer/data/results.json).

### Model lineup

| ID | Model | Params (M) | Origin |
| --- | --- | --- | --- |
| A1 | Released SegFormer-B0 | 3.72 | Reproduced |
| A2 | SegFormer-B0, fine-tuned, no weather augmentation | 3.72 | Trained here |
| A3 | SegFormer-B0, fine-tuned + weather augmentation | 3.72 | Trained here |
| A4 | **WeatherSeg-B0**: A3 + B5 distillation | 3.72 | Trained here |
| B5 | SegFormer-B5 | 84.6 | Reproduced |
| M2F-L | Mask2Former Swin-L | 215.5 | Reproduced |
| EoMT-L | EoMT-Large | 319.0 | Reproduced |

### Controlled experiments

**Clean Cityscapes val (500 images).** WeatherSeg-B0 keeps road IoU at 98.00 and loses 0.87 mIoU against A1, within the 1.5-point cap set by gate G4.

| Model | mIoU | Road IoU | Road + sidewalk IoU |
| --- | --- | --- | --- |
| A1: Released SegFormer-B0 | 76.19 | 98.00 | 98.60 |
| A2: fine-tuned, no weather aug | 76.31 | 98.12 | 98.61 |
| A3: + weather aug | 75.35 | 98.08 | 98.60 |
| **WeatherSeg-B0** (A4) | 75.32 | 98.00 | 98.57 |
| SegFormer-B5 | 82.22 | 98.42 | 98.79 |
| Mask2Former Swin-L | 83.10 | 98.66 | 98.89 |
| EoMT-Large | 84.16 | 98.51 | 98.80 |

**Synthetic weather sweep (n=100 per cell, 15 cells, 1,500 frames per model).** Fog, night, rain, snow, and glare at severities 1, 3, and 5, generated from Cityscapes val with seed 2026. Every model is scored on the same evenly strided 100 indices (0, 5, ..., 495) per cell, so results compare across models but are noisier than a full 500-image sweep. Per-condition columns are mean mIoU over the three severities.

| Model | Mean mIoU | Mean road IoU | Fog | Night | Rain | Snow | Glare | Relative mIoU drop from clean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1: Released SegFormer-B0 | 49.13 | 71.51 | 20.77 | 19.16 | 67.99 | 71.14 | 66.60 | 35.51% |
| A2: fine-tuned, no weather aug | 48.18 | 73.30 | 18.09 | 18.93 | 67.42 | 70.47 | 65.97 | 36.87% |
| A3: + weather aug | 59.66 | 91.93 | 56.19 | 28.36 | 71.84 | 71.37 | 70.54 | 20.83% |
| **WeatherSeg-B0** (A4) | **59.79** | **92.02** | 56.23 | 28.62 | 72.24 | 71.46 | 70.40 | 20.62% |
| SegFormer-B5 | 59.15 | 85.15 | 37.98 | 27.34 | 76.98 | 77.86 | 75.60 | 28.05% |
| Mask2Former Swin-L | 63.37 | 87.00 | 47.49 | 33.13 | 78.74 | 80.02 | 77.47 | 23.75% |
| EoMT-Large | 68.14 | 94.00 | 63.47 | 35.34 | 81.59 | 81.18 | 79.14 | 19.03% |

Mean road IoU per condition:

| Model | Fog | Night | Rain | Snow | Glare |
| --- | --- | --- | --- | --- | --- |
| A1: Released SegFormer-B0 | 12.38 | 56.34 | 96.10 | 96.70 | 96.02 |
| A2: fine-tuned, no weather aug | 23.07 | 54.78 | 96.22 | 96.32 | 96.10 |
| A3: + weather aug | 95.58 | 71.27 | 97.80 | 97.29 | 97.68 |
| **WeatherSeg-B0** (A4) | 95.52 | 72.04 | 97.73 | 97.18 | 97.64 |
| SegFormer-B5 | 65.83 | 66.56 | 97.76 | 97.48 | 98.12 |
| Mask2Former Swin-L | 65.66 | 74.52 | 98.04 | 98.25 | 98.53 |
| EoMT-Large | 95.86 | 79.20 | 98.45 | 98.23 | 98.28 |

What the ablation shows:

- Extra fine-tuning alone does not help: A2 scores 48.18 sweep mean mIoU, slightly below A1 (49.13).
- Weather augmentation does most of the work: A3 gains +11.48 over A2.
- Distillation adds +0.13 more (WeatherSeg-B0 vs A3).
- Fog is where WeatherSeg-B0 gains most on road IoU: 95.52 vs 12.38 for A1 and 65.83 for SegFormer-B5.
- Night is the weakest condition for every model. WeatherSeg-B0 night mIoU (28.62) is below Mask2Former Swin-L (33.13) and EoMT-Large (35.34).

![Ablation progression from A1 to WeatherSeg-B0 on the synthetic weather sweep and BDD100K](docs/figures/ablation_progression.png)

![Mean mIoU and road IoU across severity for each weather condition and model](docs/figures/weather_severity_curves.png)

### Real-world zero-shot evaluation

**BDD100K 10K val (1,000 real US images).** No model was trained or tuned on BDD100K. The low-light slice is the darkest 20% of frames (200) by mean ITU-R BT.601 luminance; the other 800 frames form the daytime slice.

| Model | Overall mIoU | Overall road IoU | Daytime mIoU | Daytime road IoU | Low-light mIoU | Low-light road IoU |
| --- | --- | --- | --- | --- | --- | --- |
| A1: Released SegFormer-B0 | 43.04 | 85.87 | 45.22 | 86.80 | 33.44 | 81.91 |
| A2: fine-tuned, no weather aug | 42.80 | 86.77 | 45.22 | 87.82 | 32.88 | 82.37 |
| A3: + weather aug | 46.45 | 87.65 | 47.93 | 87.83 | 37.63 | 86.89 |
| **WeatherSeg-B0** (A4) | 46.73 | 88.12 | 48.17 | 88.25 | 38.42 | 87.59 |
| SegFormer-B5 | 54.18 | 92.46 | 55.47 | 92.75 | 44.95 | 91.21 |
| Mask2Former Swin-L | 57.83 | 93.77 | 58.94 | 93.87 | 49.05 | 93.38 |
| EoMT-Large | 65.79 | 95.55 | 65.95 | 95.58 | 58.50 | 95.39 |

WeatherSeg-B0 vs A1 on BDD100K: overall +3.69 mIoU / +2.26 road IoU; low-light +4.98 mIoU / +5.69 road IoU; daytime road IoU +1.45. The large models remain clearly ahead on real BDD100K frames.

![Accuracy vs parameter count on zero-shot BDD100K](docs/figures/pareto_bdd100k.png)

**Precision.** Day 1 clean baselines for the four released models were scored in FP32. A2, A3, and WeatherSeg-B0 clean Cityscapes, all BDD100K runs, and all sweep runs used bf16 autocast on CUDA. Exported ONNX models were scored with window batch size 1.

### ONNX export, parity, and latency

WeatherSeg-B0 is exported to ONNX opset 17 at 1x3x1024x1024. FP16 is converted from FP32. INT8 uses dynamic quantization of MatMul and Gemm weights, as described in [How it works](#how-it-works). `scripts/export_onnx.py --int8-mode static` still produces the static variant.

| ONNX model | Size (MB) | Single-window pixel agreement vs PyTorch (CPU, random input) |
| --- | --- | --- |
| FP32 | 14.34 | 99.9999% |
| FP16 | 7.31 | 99.9565% |
| INT8 (dynamic) | 7.54 | 97.5229% |

| Exported model | Evaluation | PyTorch WeatherSeg-B0 | ONNX | Difference |
| --- | --- | --- | --- | --- |
| FP16 | Clean Cityscapes val mIoU (500) | 75.32 | 75.32 | -0.004 |
| FP16 | BDD100K val overall mIoU (1,000) | 46.73 | 46.74 | +0.012 |
| INT8 dynamic | BDD100K val road IoU (1,000) | 88.12 | 88.04 | -0.082 |
| INT8 dynamic | BDD100K val overall mIoU (1,000) | 46.73 | 46.68 | -0.051 |
| INT8 dynamic | Sweep mean mIoU (n=100) | 59.79 | 59.82 | +0.026 |

Latency, batch 1, p50. GPU: NVIDIA A40, 50 warm-up and 200 timed runs. CPU: 4 threads of an Intel Xeon, 10 warm-up and 50 timed runs per 1024x1024 window, 5 warm-up and 20 timed runs per full 1024x2048 frame.

| Runtime | Device | Window p50 (ms) | Window FPS | Full-frame p50 (ms) | Full-frame FPS |
| --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | NVIDIA A40 | 27.27 | 36.7 | 565.69 | 1.77 |
| ONNX Runtime FP16 | NVIDIA A40 | 18.21 | 54.9 | 483.85 | 2.07 |
| PyTorch FP32 | CPU, 4 threads | 1412.24 | 0.71 | 4634.69 | 0.22 |
| ONNX Runtime INT8 | CPU, 4 threads | 323.92 | 3.09 | 1504.52 | 0.66 |

FP16 is 1.50x faster per GPU window and 1.17x faster per full frame. INT8 is 4.36x faster per CPU window and 3.08x faster per full frame. These are offline batch-1 measurements on one GPU and one CPU host, not an end-to-end driving pipeline.

![WeatherSeg-B0 latency, PyTorch vs ONNX Runtime, per window and per full frame](docs/figures/latency_tradeoff.png)

### Gate scorecard

Gates G0-G10 were frozen before scoring in [docs/protocol.md](docs/protocol.md).

| Gate | Criterion | Status | Measured |
| --- | --- | --- | --- |
| G0 | Released checkpoints within 1.0 mIoU of published clean scores | Pass | A1 -0.01, SegFormer-B5 -0.18, Mask2Former Swin-L -0.20, EoMT-Large -0.04 |
| G1 | Label handling in both loaders | Pass | Loader unit tests in [tests/test_data.py](tests/test_data.py) |
| G2 | WeatherSeg-B0 vs A1: BDD100K road IoU >= +3.0, mIoU >= +2.0, no low-light loss, sweep mIoU >= +5.0 | **Fail** | Overall BDD100K road IoU **+2.26 vs +3.0 target**; mIoU +3.69; low-light road IoU +5.69, mIoU +4.98; sweep mean mIoU +10.66 |
| G3 | A3 and WeatherSeg-B0 beat A2 on sweep mean mIoU | Pass | A3 - A2 +11.48; WeatherSeg-B0 - A2 +11.62 |
| G4 | Clean mIoU no more than 1.5 below A1 | Pass | -0.87 |
| G5 | Smaller relative drop than A1 | Pass | Sweep 20.62% vs 35.51%; Cityscapes to BDD100K 37.96% vs 43.52% |
| G6 | FP16 within 0.2 mIoU of PyTorch | Pass | Cityscapes -0.004, BDD100K +0.012 |
| G7 | INT8 within 1.0 of FP32 | Pass | BDD100K road -0.08, mIoU -0.05, sweep +0.03 |
| G8 | INT8 CPU faster than PyTorch CPU; FP16 GPU no slower than PyTorch GPU | Pass | CPU window 323.92 vs 1412.24 ms; GPU window 18.21 vs 27.27 ms |
| G9 | All seven models and any failed gate reported | Pass | Reported above; G2 reported as failed |
| G10 | Static viewer with slider, severity control, GT toggle, table, gallery | Pass | [viewer/](viewer/) loads from static files |

### Limitations and honest findings

- **Gate G2 missed on one of four conditions.** Overall BDD100K road IoU improved by +2.26, short of the +3.0 target. Most of the gain comes from low-light frames (+5.69 road IoU); daytime road IoU improved by only +1.45.
- **Clean-accuracy trade-off.** WeatherSeg-B0 clean Cityscapes mIoU is 0.87 below A1 (75.32 vs 76.19).
- **Synthetic weather is not real weather.** The sweep corrupts Cityscapes images and uses n=100 images per cell.
- **Large models lead on real BDD100K.** Overall mIoU is 54.18 to 65.79 for B5, Mask2Former, and EoMT, vs 46.73 for WeatherSeg-B0.
- **Some daytime BDD100K frames get worse.** Three frames where WeatherSeg-B0 trails A1 on road IoU by 7.6 to 8.6 points are in the viewer gallery.
- **Distillation adds little** over weather augmentation alone on the sweep (+0.13 mIoU).
- **Latency** was measured on one GPU and one CPU host.

## Reproduce locally

Prerequisites: Python 3.11 (the package requires >= 3.10), [uv](https://docs.astral.sh/uv/), and git. Training, full evaluation, and GPU latency need a CUDA GPU; the tests and the viewer run on CPU.

```bash
git clone https://github.com/rao305/weather-seg.git
cd weather-seg
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch>=2.3.0" "onnx>=1.16.0" "onnxruntime>=1.18.0" "onnxconverter-common>=1.14.0" "pyyaml>=6.0"
uv pip install --python .venv/bin/python -e ".[dev,augment]"
```

### Quick smoke test

```bash
.venv/bin/pytest                  # CPU unit tests
.venv/bin/ruff check .
.venv/bin/ruff format --check .

python3 -m http.server --directory viewer 8000
# open http://localhost:8000/  (serving over HTTP is required; opening index.html directly blocks fetch of the JSON files)
```

The committed results bundle [`viewer/data/results.json`](viewer/data/results.json) holds every number in the tables above. The charts can be regenerated from it without a GPU or datasets; this needs matplotlib, which is not in the extras above:

```bash
uv pip install --python .venv/bin/python matplotlib
.venv/bin/python scripts/generate_charts.py
```

On a clean checkout, `pytest` reports 94 passed and 1 skipped: one results-bundle test is skipped because the local `results/` directory is not committed.

### Full training, evaluation, and export

Full runs need the training extra and the datasets. `scripts/runpod/download_data.sh [data_root]` downloads Cityscapes (`Chris1/cityscapes_segmentation`) and BDD100K 10K (`dronefreak/BDD100K-Semantic-Segmentation`) from Hugging Face. For GPU training, install `".[dev,train]"` with a CUDA build of PyTorch instead of the CPU wheels above.

```bash
uv pip install --python .venv/bin/python -e ".[dev,train]"

# Training: A2, A3, WeatherSeg-B0 (A4)
.venv/bin/python scripts/train.py --ablation no_aug --data-dir data/cityscapes --output-dir checkpoints/A2
.venv/bin/python scripts/train.py --ablation weather_aug --data-dir data/cityscapes --output-dir checkpoints/A3
.venv/bin/python scripts/train.py --ablation weather_aug_distill --data-dir data/cityscapes --output-dir checkpoints/A4_weather_aug_distill

# Evaluation: clean Cityscapes, zero-shot BDD100K, synthetic weather sweep (n=100)
.venv/bin/python scripts/eval.py --model segformer_b0 --checkpoint checkpoints/A4_weather_aug_distill/best.pt \
  --dataset cityscapes --data-dir data/cityscapes --output results/day2/A4_cityscapes_clean.json
.venv/bin/python scripts/eval.py --model segformer_b0 --checkpoint checkpoints/A4_weather_aug_distill/best.pt \
  --dataset bdd100k --data-dir data/bdd100k --luminance-slices data/bdd100k_luminance_slices.json \
  --output results/day2/bdd100k/A4_bdd100k_val.json
.venv/bin/python scripts/precache_weather_sweep.py --data-dir data/cityscapes --sweep-max-images 100 --cache-dir sweep_cache_n100
.venv/bin/python scripts/eval.py --model segformer_b0 --checkpoint checkpoints/A4_weather_aug_distill/best.pt \
  --dataset cityscapes_sweep --data-dir data/cityscapes --sweep-max-images 100 --sweep-cache-dir sweep_cache_n100 \
  --output results/day2/weather_sweep/A4_cityscapes_sweep_n100.json

# ONNX export (dynamic INT8 by default) and scoring of an exported model
.venv/bin/python scripts/export_onnx.py --checkpoint checkpoints/A4_weather_aug_distill/best.pt --output-dir results/day3/onnx
.venv/bin/python scripts/eval.py --model segformer_b0 --onnx-path results/day3/onnx/b0_hardened_fp16.onnx \
  --dataset cityscapes --data-dir data/cityscapes --output results/day3/onnx_eval/fp16_cityscapes_clean.json

# Latency
.venv/bin/python scripts/bench_latency.py --runtime pytorch --model segformer_b0 \
  --checkpoint checkpoints/A4_weather_aug_distill/best.pt --device cuda --dtype fp32 \
  --scope both --output results/day3/bench/b0_pt_cuda_fp32.json
.venv/bin/python scripts/bench_latency.py --runtime onnxruntime --onnx-path results/day3/onnx/b0_hardened_int8.onnx \
  --provider CPUExecutionProvider --threads 4 --scope both --output results/day3/bench/b0_ort_cpu_int8.json
```

There is no single command that reruns every experiment; the full set was run as staged GPU jobs. RunPod helpers in [`scripts/runpod/`](scripts/runpod/) default to `--dry-run` unless `--execute` is passed.

## Explore the code

| Area | Location |
| --- | --- |
| Weather augmentation and severity sweep | [src/weather_seg/augment/weather.py](src/weather_seg/augment/weather.py), [src/weather_seg/augment/sweep_cache.py](src/weather_seg/augment/sweep_cache.py) |
| Fine-tuning and distillation loss | [src/weather_seg/train/trainer.py](src/weather_seg/train/trainer.py) |
| Model wrappers (SegFormer-B0/B5, Mask2Former, EoMT) | [src/weather_seg/models/registry.py](src/weather_seg/models/registry.py) |
| Sliding-window inference and metrics | [src/weather_seg/eval/](src/weather_seg/eval/) |
| Dataset loaders and label mapping | [src/weather_seg/data/](src/weather_seg/data/) |
| ONNX export and quantization | [src/weather_seg/export/onnx_export.py](src/weather_seg/export/onnx_export.py) |
| Tests | [tests/](tests/) |
| Experiment scripts | [scripts/train.py](scripts/train.py), [scripts/eval.py](scripts/eval.py), [scripts/export_onnx.py](scripts/export_onnx.py), [scripts/bench_latency.py](scripts/bench_latency.py) |
| Results bundle, charts, viewer samples | [scripts/build_results_bundle.py](scripts/build_results_bundle.py), [scripts/generate_charts.py](scripts/generate_charts.py), [scripts/render_viewer_samples.py](scripts/render_viewer_samples.py) |
| Committed results | [viewer/data/results.json](viewer/data/results.json), [viewer/assets/samples/manifest.json](viewer/assets/samples/manifest.json) |
| Frozen protocol and gates | [docs/protocol.md](docs/protocol.md) |
| Static viewer | [viewer/](viewer/) |
| CI | [.github/workflows/ci.yml](.github/workflows/ci.yml) |

Datasets and models used: [Cityscapes](https://www.cityscapes-dataset.com/) (via [`Chris1/cityscapes_segmentation`](https://huggingface.co/datasets/Chris1/cityscapes_segmentation)), BDD100K (via [`dronefreak/BDD100K-Semantic-Segmentation`](https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation)), [SegFormer](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024) ([B5](https://huggingface.co/nvidia/segformer-b5-finetuned-cityscapes-1024-1024)), [Mask2Former Swin-L](https://huggingface.co/facebook/mask2former-swin-large-cityscapes-semantic), and [EoMT-Large](https://huggingface.co/tue-mps/cityscapes_semantic_eomt_large_1024). Dataset and checkpoint licenses are those of their publishers.

## Project status

- **Complete:** all seven models scored on clean Cityscapes val, zero-shot BDD100K val (overall, daytime, low-light), and the n=100 synthetic weather sweep; ONNX FP32/FP16/INT8 export with parity and latency measurements; result figures; static viewer; CI with ruff and pytest.
- **Experimental or unverified:** the ACDC evaluation hook (`--dataset acdc`) is implemented but ACDC has not been scored. Trained checkpoints and ONNX files are not committed to the repository. The static viewer replays pre-rendered predictions.
- **Out of scope:** live video or streaming inference, deployment on embedded hardware such as Jetson, and real adverse-weather datasets with labels.
- **License:** no license file is committed yet, so reuse terms are not specified.
- **Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md).

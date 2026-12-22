# weather-seg: WeatherSeg-B0

Weather-hardened drivable-area segmentation. **WeatherSeg-B0**, a 3.7M-parameter SegFormer-B0, is fine-tuned on Cityscapes with adverse-weather augmentation and logit distillation from SegFormer-B5, then compared with three large open-source models (SegFormer-B5, Mask2Former Swin-L, EoMT-Large) on clean Cityscapes val, a synthetic weather severity sweep, and zero-shot BDD100K 10K val. WeatherSeg-B0 is exported to ONNX in FP32, FP16, and INT8 and benchmarked on GPU and CPU. Results are browsable in a static viewer under [\`viewer/\`](viewer/).

## Headline results

- **Adverse-weather sweep.** **WeatherSeg-B0** (3.7M params) reaches 59.79 mean mIoU and 92.02 mean road IoU, ahead of SegFormer-B5 (84.6M) at 59.15 mIoU and 85.15 road IoU. WeatherSeg-B0 is +5.02 road IoU above Mask2Former Swin-L (215.5M, 87.00) and 1.98 road IoU behind EoMT-Large (319M, 94.00) with about 86x fewer parameters.
- **Zero-shot BDD100K.** WeatherSeg-B0 improves low-light road IoU by +5.69 over the released B0 (A1), from 81.91 to 87.59. Overall BDD100K road IoU improves by +2.26 (85.87 to 88.12) and overall mIoU by +3.69. The large models remain well ahead on real BDD100K frames.
- **Clean Cityscapes.** WeatherSeg-B0 scores 75.32 mIoU, 0.87 below A1 (76.19), inside the 1.5-point regression cap.
- **Export.** ONNX FP16 matches PyTorch WeatherSeg-B0 within 0.01 mIoU and runs a 1024x1024 window 1.50x faster on an NVIDIA A40 (18.21 ms vs 27.27 ms p50). Dynamic INT8 stays within 0.08 of FP32 on BDD100K road IoU and mIoU and runs a window 4.36x faster than PyTorch FP32 on a 4-thread Xeon CPU (323.92 ms vs 1412.24 ms p50).
- **Missed target.** Gate G2 required WeatherSeg-B0 to beat A1 by at least +3.0 road IoU on overall BDD100K val. The measured gain is +2.26, so G2 fails. See the [gate scorecard](#gate-scorecard-g0-g10).

## Models

| ID | Model | Params (M) | Training |
| --- | --- | --- | --- |
| A1 | Released SegFormer-B0 | 3.7 | none (released checkpoint) |
| A2 | SegFormer-B0 | 3.7 | Cityscapes fine-tune, standard augmentation |
| A3 | SegFormer-B0 | 3.7 | Cityscapes fine-tune + adverse-weather augmentation |
| A4 | **WeatherSeg-B0** (SegFormer-B0) | 3.7 | A3 recipe + clean-to-weather logit distillation from frozen SegFormer-B5 |
| B5 | SegFormer-B5 | 84.6 | none (released checkpoint) |
| M2F-L | Mask2Former Swin-L | 215.5 | none (released checkpoint) |
| EoMT-L | EoMT-Large | 319.0 | none (released checkpoint) |

The four SegFormer-B0 rows are the controlled ablation stages A1 to A4. The final stage, A4 (adverse-weather augmentation + B5 distillation), is the flagship model and is called **WeatherSeg-B0** throughout this README, the figures, and the viewer.

## Evaluation protocol

Datasets, splits, inference settings, and gates are frozen in [\`docs/protocol.md\`](docs/protocol.md). Every model uses 1024x1024 sliding windows with stride 768 and no test-time augmentation. Road IoU (Cityscapes trainId 0) is the primary drivable-area metric; 19-class mIoU is reported alongside.

- **Clean Cityscapes val:** all 500 images.
- **Zero-shot BDD100K 10K val:** all 1,000 images. The low-light slice is the darkest 20% of frames (200) by mean BT.601 luminance; the other 800 frames form the daytime slice.
- **Synthetic weather sweep:** fog, night, rain, snow, and glare at severities 1, 3, and 5 (15 cells), generated from Cityscapes val with a fixed seed (2026). All sweep numbers in this README use a deterministic evenly strided subset of **n=100** Cityscapes val images per cell (indices 0, 5, 10, ..., 495), the same 100 indices for every model. Sweep results are therefore comparable across models but noisier than a full 500-image sweep.
- **Precision:** the Day 1 clean baselines for the four released models were scored in FP32. A2, A3, and WeatherSeg-B0 (A4) clean Cityscapes, all BDD100K runs, and all sweep runs used bf16 autocast on CUDA. Exported ONNX models were scored in FP32 (FP16 graph for the FP16 model) with window batch size 1.

## Results

### Clean Cityscapes val (500 images)

| Model | Params (M) | mIoU | Road IoU | Road + sidewalk IoU |
| --- | --- | --- | --- | --- |
| A1: Released SegFormer-B0 | 3.7 | 76.19 | 98.00 | 98.60 |
| A2: B0 fine-tuned, no weather aug | 3.7 | 76.31 | 98.12 | 98.61 |
| A3: B0 fine-tuned + weather aug | 3.7 | 75.35 | 98.08 | 98.60 |
| **WeatherSeg-B0** (A4): weather aug + B5 distillation | 3.7 | 75.32 | 98.00 | 98.57 |
| SegFormer-B5 | 84.6 | 82.22 | 98.42 | 98.79 |
| Mask2Former Swin-L | 215.5 | 83.10 | 98.66 | 98.89 |
| EoMT-Large | 319.0 | 84.16 | 98.51 | 98.80 |

### Zero-shot BDD100K val (1,000 images)

| Model | Overall mIoU | Overall road IoU | Daytime mIoU | Daytime road IoU | Low-light mIoU | Low-light road IoU |
| --- | --- | --- | --- | --- | --- | --- |
| A1: Released SegFormer-B0 | 43.04 | 85.87 | 45.22 | 86.80 | 33.44 | 81.91 |
| A2: B0 fine-tuned, no weather aug | 42.80 | 86.77 | 45.22 | 87.82 | 32.88 | 82.37 |
| A3: B0 fine-tuned + weather aug | 46.45 | 87.65 | 47.93 | 87.83 | 37.63 | 86.89 |
| **WeatherSeg-B0** (A4): weather aug + B5 distillation | 46.73 | 88.12 | 48.17 | 88.25 | 38.42 | 87.59 |
| SegFormer-B5 | 54.18 | 92.46 | 55.47 | 92.75 | 44.95 | 91.21 |
| Mask2Former Swin-L | 57.83 | 93.77 | 58.94 | 93.87 | 49.05 | 93.38 |
| EoMT-Large | 65.79 | 95.55 | 65.95 | 95.58 | 58.50 | 95.39 |

### Synthetic weather sweep (n=100 per cell, 15 cells)

Mean mIoU over the 15 cells, with per-condition means over the three severities:

| Model | Mean mIoU | Mean road IoU | Fog | Night | Rain | Snow | Glare | Relative drop from clean (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1: Released SegFormer-B0 | 49.13 | 71.51 | 20.77 | 19.16 | 67.99 | 71.14 | 66.60 | 35.51 |
| A2: B0 fine-tuned, no weather aug | 48.18 | 73.30 | 18.09 | 18.93 | 67.42 | 70.47 | 65.97 | 36.87 |
| A3: B0 fine-tuned + weather aug | 59.66 | 91.93 | 56.19 | 28.36 | 71.84 | 71.37 | 70.54 | 20.83 |
| **WeatherSeg-B0** (A4): weather aug + B5 distillation | 59.79 | 92.02 | 56.23 | 28.62 | 72.24 | 71.46 | 70.40 | 20.62 |
| SegFormer-B5 | 59.15 | 85.15 | 37.98 | 27.34 | 76.98 | 77.86 | 75.60 | 28.05 |
| Mask2Former Swin-L | 63.37 | 87.00 | 47.49 | 33.13 | 78.74 | 80.02 | 77.47 | 23.75 |
| EoMT-Large | 68.14 | 94.00 | 63.47 | 35.34 | 81.59 | 81.18 | 79.14 | 19.03 |

Mean road IoU per condition:

| Model | Fog | Night | Rain | Snow | Glare |
| --- | --- | --- | --- | --- | --- |
| A1: Released SegFormer-B0 | 12.38 | 56.34 | 96.10 | 96.70 | 96.02 |
| A2: B0 fine-tuned, no weather aug | 23.07 | 54.78 | 96.22 | 96.32 | 96.10 |
| A3: B0 fine-tuned + weather aug | 95.58 | 71.27 | 97.80 | 97.29 | 97.68 |
| **WeatherSeg-B0** (A4): weather aug + B5 distillation | 95.52 | 72.04 | 97.73 | 97.18 | 97.64 |
| SegFormer-B5 | 65.83 | 66.56 | 97.76 | 97.48 | 98.12 |
| Mask2Former Swin-L | 65.66 | 74.52 | 98.04 | 98.25 | 98.53 |
| EoMT-Large | 95.86 | 79.20 | 98.45 | 98.23 | 98.28 |

Weather augmentation does most of the work: A3 gains +11.48 sweep mean mIoU over A2, and distillation adds only +0.13 more (WeatherSeg-B0 vs A3). Night is the weakest condition for every model, and WeatherSeg-B0 trails Mask2Former Swin-L and EoMT-Large there.

![Accuracy vs. model size on zero-shot BDD100K](docs/figures/pareto_bdd100k.png)

![Ablation progression from A1 to WeatherSeg-B0](docs/figures/ablation_progression.png)

![Synthetic weather severity curves](docs/figures/weather_severity_curves.png)

## ONNX export, parity, and latency

WeatherSeg-B0 is exported to ONNX opset 17 at 1x3x1024x1024. FP16 is converted from FP32. INT8 uses **dynamic** quantization of MatMul and Gemm weights (QInt8, per-channel), leaving activations and convolutions in FP32.

The first INT8 candidate used static QDQ calibration. It passed the single-sample logit check but collapsed on dark frames in the sweep, mainly because the attention score and context MatMuls were quantized with activation ranges calibrated on brighter images. Dynamic quantization of the constant-weight MatMuls and Gemms avoids activation calibration and keeps accuracy, at the cost of leaving convolutions in FP32. That is why the INT8 file (7.54 MB) is slightly larger than FP16 (7.31 MB). \`scripts/export_onnx.py --int8-mode static\` still produces the static variant.

### Export sizes and single-window logit parity (CPU, random input)

| ONNX model | Size (MB) | Max abs logit diff | Mean abs logit diff | Pixel agreement (%) |
| --- | --- | --- | --- | --- |
| FP32 | 14.34 | 1.9e-05 | 1.9e-06 | 99.9999 |
| FP16 | 7.31 | 0.026 | 0.0026 | 99.9565 |
| INT8 (dynamic) | 7.54 | 0.724 | 0.088 | 97.5229 |

### Dataset-level parity

| Exported model | Evaluation | PyTorch WeatherSeg-B0 | ONNX | Difference |
| --- | --- | --- | --- | --- |
| FP16 | Clean Cityscapes val mIoU (500) | 75.32 | 75.32 | -0.004 |
| FP16 | BDD100K val overall mIoU (1,000) | 46.73 | 46.74 | +0.012 |
| INT8 dynamic | BDD100K val road IoU (1,000) | 88.12 | 88.04 | -0.082 |
| INT8 dynamic | BDD100K val overall mIoU (1,000) | 46.73 | 46.68 | -0.051 |
| INT8 dynamic | Sweep mean mIoU (n=100) | 59.79 | 59.82 | +0.026 |

### Latency (batch 1)

GPU runs used an NVIDIA A40 with 50 warm-up and 200 timed runs. CPU runs used ONNX Runtime or PyTorch on 4 threads of an Intel Xeon CPU, with 10 warm-up and 50 timed runs per 1024x1024 window and 5 warm-up and 20 timed runs per full 1024x2048 frame (sliding window, stride 768).

| Runtime | Device | Window p50 (ms) | Window p95 (ms) | Window FPS | Full-frame p50 (ms) | Full-frame FPS |
| --- | --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | NVIDIA A40 | 27.27 | 27.44 | 36.7 | 565.69 | 1.77 |
| ONNX Runtime FP16 | NVIDIA A40 | 18.21 | 18.43 | 54.9 | 483.85 | 2.07 |
| PyTorch FP32 | CPU, 4 threads | 1412.24 | 1469.24 | 0.71 | 4634.69 | 0.22 |
| ONNX Runtime INT8 | CPU, 4 threads | 323.92 | 342.32 | 3.09 | 1504.52 | 0.66 |

FP16 is 1.50x faster than PyTorch FP32 per GPU window and 1.17x faster per full frame. INT8 is 4.36x faster per CPU window and 3.08x faster per full frame.

![WeatherSeg-B0 latency: PyTorch vs ONNX Runtime](docs/figures/latency_tradeoff.png)

## Gate scorecard (G0-G10)

| Gate | Criterion | Status | Measured |
| --- | --- | --- | --- |
| G0 | Released checkpoints within 1.0 mIoU of published clean scores | Pass | A1 -0.01, SegFormer-B5 -0.18, Mask2Former Swin-L -0.20, EoMT-Large -0.04 |
| G1 | Label handling in both loaders | Pass | Covered by loader unit tests in \`tests/test_data.py\` (CI) |
| G2 | WeatherSeg-B0 vs A1: BDD100K road IoU >= +3.0, mIoU >= +2.0, no low-light loss, sweep mIoU >= +5.0 | **Fail** | Overall BDD100K road IoU **+2.26 vs +3.0 target**; mIoU +3.69; low-light road IoU +5.69, low-light mIoU +4.98; sweep mean mIoU +10.66 |
| G3 | A3 and WeatherSeg-B0 beat A2 on sweep mean mIoU | Pass | A3 - A2 +11.48, WeatherSeg-B0 - A2 +11.62 |
| G4 | WeatherSeg-B0 clean mIoU no more than 1.5 below A1 | Pass | -0.87 |
| G5 | WeatherSeg-B0 relative drop smaller than A1 | Pass | Sweep 20.62% vs 35.51%; Cityscapes to BDD100K 37.96% vs 43.52% |
| G6 | FP16 within 0.2 mIoU of PyTorch WeatherSeg-B0 | Pass | Cityscapes -0.004, BDD100K +0.012 |
| G7 | INT8 within 1.0 of FP32 WeatherSeg-B0 | Pass | BDD100K road -0.08, mIoU -0.05, sweep +0.03 |
| G8 | INT8 CPU faster than PyTorch CPU; FP16 GPU no slower than PyTorch GPU | Pass | CPU window 323.92 vs 1412.24 ms; GPU window 18.21 vs 27.27 ms |
| G9 | README reports all seven models and any failed gate | Pass | All seven models, clean, sweep, and BDD100K overall and slices above; G2 reported as failed |
| G10 | Static viewer with slider, severity control, GT toggle, table, gallery | Pass | \`viewer/\` loads from static files; manifest has 3 Cityscapes sweep scenes and 7 BDD100K frames |

G2 fails on one of its four conditions. Most of the overall BDD100K road IoU gain comes from low-light frames; on daytime frames WeatherSeg-B0 improves road IoU by only +1.45 over A1 (86.80 to 88.25).

## Limitations

- The sweep uses synthetic corruptions of Cityscapes and n=100 images per cell, so it measures controlled robustness, not real weather.
- On real BDD100K, the large models keep a clear lead (overall mIoU 54.18 to 65.79 vs 46.73 for WeatherSeg-B0). Hardening closes part of the gap to A1 but not to B5 or larger.
- Night remains hard: WeatherSeg-B0 night sweep mIoU is 28.62, and severe night drops further. Synthetic night does not reproduce real low-light sensor noise, and the BDD100K low-light slice is defined by luminance only.
- Some BDD100K daytime frames are worse with WeatherSeg-B0 than with A1; three such failure cases are shown in the viewer gallery.
- Latency was measured on one GPU (A40) and one CPU host; other hardware will give different speedups.
- Distillation from B5 adds little over weather augmentation alone on the sweep (+0.13 mIoU).

## Static viewer

The viewer is plain HTML, CSS, and JavaScript with no backend or build step. It shows a draggable A1/WeatherSeg-B0 comparison slider, condition and severity controls, a ground-truth toggle, the seven-model robustness table, the BDD100K low-light win and failure gallery, the gate scorecard, and latency. Serve it over HTTP (opening \`index.html\` directly blocks \`fetch\` of the JSON files):

\`\`\`bash
python3 -m http.server --directory viewer 8000
# open http://localhost:8000/
\`\`\`

Regenerate the data bundle and figures from local result files:

\`\`\`bash
python scripts/build_results_bundle.py --results-dir results   # writes viewer/data/results.json
python scripts/generate_charts.py                              # writes docs/figures/ and viewer/assets/charts/
python scripts/render_viewer_samples.py --output-dir viewer/assets/samples
\`\`\`

## Reproducing

\`\`\`bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch>=2.3.0" "onnx>=1.16.0" "onnxruntime>=1.18.0" "onnxconverter-common>=1.14.0" "pyyaml>=6.0"
uv pip install --python .venv/bin/python -e ".[dev,augment]"
\`\`\`

Datasets are expected under \`data/\` (see \`scripts/runpod/download_data.sh\`).

\`\`\`bash
# Training (A2, A3, A4)
python scripts/train.py --ablation no_aug --data-dir data/cityscapes --output-dir checkpoints/A2
python scripts/train.py --ablation weather_aug --data-dir data/cityscapes --output-dir checkpoints/A3
python scripts/train.py --ablation weather_aug_distill --data-dir data/cityscapes --output-dir checkpoints/A4_weather_aug_distill

# Evaluation
python scripts/eval.py --model segformer_b0 --dataset cityscapes --data-dir data/cityscapes --output results/day1/segformer_b0_cityscapes_clean.json
python scripts/eval.py --model segformer_b0 --checkpoint checkpoints/A4_weather_aug_distill/best.pt \
  --dataset bdd100k --data-dir data/bdd100k --luminance-slices data/bdd100k_luminance_slices.json --output results/day2/bdd100k/A4_bdd100k_val.json
python scripts/precache_weather_sweep.py --data-dir data/cityscapes --sweep-max-images 100 --cache-dir sweep_cache_n100
python scripts/eval.py --model segformer_b0 --checkpoint checkpoints/A4_weather_aug_distill/best.pt \
  --dataset cityscapes_sweep --data-dir data/cityscapes --sweep-max-images 100 --sweep-cache-dir sweep_cache_n100 \
  --output results/day2/weather_sweep/A4_cityscapes_sweep_n100.json

# ONNX export (dynamic INT8 by default) and scoring of exported models
python scripts/export_onnx.py --checkpoint checkpoints/A4_weather_aug_distill/best.pt --output-dir results/day3/onnx
python scripts/eval.py --model segformer_b0 --onnx-path results/day3/onnx/b0_hardened_fp16.onnx \
  --dataset cityscapes --data-dir data/cityscapes --output results/day3/onnx_eval/fp16_cityscapes_clean.json

# Latency
python scripts/bench_latency.py --runtime pytorch --model segformer_b0 \
  --checkpoint checkpoints/A4_weather_aug_distill/best.pt --device cuda --dtype fp32 \
  --scope both --output results/day3/bench/b0_pt_cuda_fp32.json
python scripts/bench_latency.py --runtime onnxruntime --onnx-path results/day3/onnx/b0_hardened_int8.onnx \
  --provider CPUExecutionProvider --threads 4 --scope both --output results/day3/bench/b0_ort_cpu_int8.json
\`\`\`

RunPod helpers in \`scripts/runpod/\` default to \`--dry-run\` unless \`--execute\` is passed.

## Repository layout

\`\`\`text
src/weather_seg/
  data/       # Cityscapes (labelIds -> trainIds), BDD100K 10K
  augment/    # Albumentations adverse-weather training, severity sweep, sweep cache
  models/     # Unified 1024x1024 wrappers for SegFormer-B0/B5, Mask2Former, EoMT
  eval/       # Sliding-window inference, metrics
  train/      # Fine-tuning and clean-to-weather distillation
  export/     # ONNX FP32/FP16/INT8 export, parity, latency
scripts/      # train, eval, export_onnx, bench_latency, bundle, charts, viewer samples
viewer/       # Static results viewer, data bundle, charts, sample frames
docs/
  protocol.md # Frozen evaluation protocol and gates G0-G10
  figures/    # Result figures (PNG 300 DPI and SVG)
tests/        # CPU unit tests
\`\`\`

## Development checks

\`\`\`bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest
\`\`\`

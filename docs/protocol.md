# Frozen Evaluation Protocol and Gates

This document locks the datasets, splits, inference procedure, metrics, and pass/fail gates (G0–G10) for `weather-seg`. Any change after baseline scoring begins must be recorded here with a date and reason.

## 1. Datasets and Label Handling

- **Cityscapes** (`Chris1/cityscapes_segmentation` on Hugging Face): 2,975 train / 500 val images at 2048×1024. Masks are stored as RGB PNGs with identical channels encoding Cityscapes **labelIds (0–33)** and are mapped via the official Cityscapes LUT to **trainIds (0–18, 255 ignore)**.
- **BDD100K 10K Semantic Segmentation** (`dronefreak/BDD100K-Semantic-Segmentation` on Hugging Face): 7,000 train / 1,000 val images (mostly 1280×720 landscape, with 2 portrait 720×1280 frames in val). Masks are single-channel `*_train_id.png` files already encoded as **trainIds (0–18, 255 ignore)**. No labelId remapping is applied; masks are validated directly against `{0..18, 255}`.
- **Optional ACDC hook**: the evaluation CLI accepts `--acdc-dir <path>` to score ACDC val if present locally. Nothing in v1 depends on ACDC.

## 2. Splits and Anti-Leakage Rules

| Split | Size | Purpose |
| --- | --- | --- |
| Cityscapes train (minus dev) | 2,675 | Fine-tuning and distillation training |
| Cityscapes synthetic-weather dev | 300 (fixed subset of train) | Hyperparameter tuning and checkpoint selection only |
| Clean Cityscapes val | 500 | Final clean scoring only |
| Held-out synthetic weather severity sweep | 500 × 5 conditions × 3 severities | Final controlled robustness scoring (fog, night, rain, snow, glare at severities 1, 3, 5; fixed seed distinct from dev) |
| Zero-shot BDD100K val | 1,000 | Final real-world out-of-distribution scoring (never used for training or tuning) |

### BDD100K Luminance Slicing

Because `BDD100K-Period-Classification` val metadata has 0/1,000 ID overlap with BDD100K 10K segmentation val, the primary low-light/night slice is defined deterministically from image luminance alone before any model is scored:

- **Low-light / night slice**: darkest 20% of BDD100K val frames by mean ITU-R BT.601 luminance (`0.299 R + 0.587 G + 0.114 B`).
- **Daytime slice**: remaining 80% of frames.
- **Optional attribute slices**: joined from `BDD100K-Period-Classification` and `BDD100K-Weather-Classification` `metadata.jsonl` files only if coverage is verified across train/val/test metadata.

## 3. Inference Protocol

- **Window size and stride**: 1024×1024 sliding window with 768-pixel stride across the full frame; overlapping logits are averaged before `argmax`.
- **Arbitrary / portrait frames**: frames smaller than 1024 along either axis (including 720×1280 landscape and 1280×720 portrait BDD100K frames) use one consistent policy across all models (`pad` with zero-padded logits cropped back to original `H×W`, or `resize_short_side` to 1024 and un-resized back to original `H×W`). The chosen policy is recorded in every results JSON.
- **Test-time augmentation**: off for the main table.
- **Processor overrides**: SegFormer processors default to 512; all SegFormer runs explicitly enforce 1024×1024 inputs. Mask2Former uses `post_process_semantic_segmentation` (never panoptic). EoMT uses `EomtForUniversalSegmentation` semantic post-processing.
- **Ignore pixels**: `trainId == 255` is excluded from all confusion-matrix counts.

## 4. Metrics

- **Overall mIoU**: mean IoU across all 19 Cityscapes classes (`trainIds 0..18`).
- **Primary drivable-area IoU**: `road` IoU (`trainId 0`).
- **Secondary drivable-area IoU**: merged `road + sidewalk` IoU (`trainIds 0 + 1`).
- **Robustness drop**:
  - Synthetic sweep: `mIoU_clean - mIoU_corrupted` (points) and `(mIoU_clean - mIoU_corrupted) / mIoU_clean` (relative %).
  - Dataset shift: `mIoU_Cityscapes_val - mIoU_BDD_val` (points and relative %).
- **Efficiency**: parameter count, checkpoint/ONNX file size (MB), batch-1 p50 and p95 latency (ms) over at least 200 timed runs after 50 warm-up runs with GPU synchronization, and FPS (`1000 / p50_ms`), reported for both a single 1024×1024 window and end-to-end full-frame sliding window along with exact GPU/CPU hardware and thread count.

## 5. Model Lineup

- `A1`: Released `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (~3.7M params, as-is).
- `A2`: SegFormer-B0 fine-tuned on Cityscapes without weather augmentation.
- `A3`: SegFormer-B0 fine-tuned on Cityscapes with adverse-weather augmentation.
- `A4`: SegFormer-B0 fine-tuned with adverse-weather augmentation + clean-to-weather logit distillation from frozen `SegFormer-B5`.
  - Display name: `A4` is the final ablation stage and is shown as **WeatherSeg-B0** in the README, figures, and viewer. The gate definitions below are unchanged.
- Large open-source baselines (evaluated as-is): `SegFormer-B5` (~84.6M), `Mask2Former Swin-L` (~216M), `EoMT-Large` (~319M).

## 6. Frozen Evaluation Gates (G0–G10)

| Gate | Pass Condition |
| --- | --- |
| **G0 Protocol sanity** | Released B0 and B5 clean Cityscapes val mIoU are within 1.0 point of NVIDIA's published scores after `labelId -> trainId` mapping. Mask2Former and EoMT are verified the same way against their published clean scores. Any miss blocks downstream comparisons until explained. |
| **G1 Label handling** | Cityscapes masks map from `labelIds` to `trainIds` in `{0..18, 255}`, and BDD100K masks contain only `trainIds` in `{0..18, 255}`. Unit tests on both loaders pass. |
| **G2 Gain over released B0** | `A4` beats `A1` on zero-shot BDD100K val `road` IoU by at least 3.0 points and overall `mIoU` by at least 2.0 points, and does not lose to `A1` on the BDD100K low-light/night slice (`road` IoU and `mIoU`). `A4` also beats `A1` on mean synthetic sweep `mIoU` by at least 5.0 points. |
| **G3 Weather augmentation matters** | `A3` beats `A2` on mean synthetic sweep `mIoU`, and `A4` beats `A2` on mean synthetic sweep `mIoU`. BDD100K val results for `A2`, `A3`, and `A4` are reported alongside. |
| **G4 Clean regression cap** | `A4` clean Cityscapes val `mIoU` is no more than 1.5 points below `A1`. |
| **G5 Robustness drop** | `A4` has a smaller relative `mIoU` drop than `A1` on the synthetic sweep (clean to mean corrupted) and a smaller relative drop than `A1` from clean Cityscapes val to BDD100K val. |
| **G6 ONNX FP16 parity** | FP16 ONNX `A4` is within 0.2 `mIoU` of PyTorch `A4` on Cityscapes val and BDD100K val with identical preprocessing. |
| **G7 ONNX INT8 parity** | INT8 ONNX `A4` is within 1.0 `mIoU` of FP32 `A4` on BDD100K val `road` IoU and overall `mIoU`, and within 1.0 on mean synthetic sweep `mIoU`. |
| **G8 Export speed** | INT8 ONNX Runtime on CPU is faster (p50) than PyTorch FP32 on CPU for B0 at batch 1; FP16 ONNX Runtime on GPU is no slower than PyTorch FP32 on GPU. |
| **G9 Honesty** | The README reports all seven models, clean, synthetic sweep, and BDD100K overall and slice results, and any gate that fails. |
| **G10 Viewer** | The static viewer builds, loads with no backend, and shows the comparison slider, severity slider, ground-truth toggle, condition table, and failure gallery from committed static assets. |

## 7. Evaluation Runtime Options (added 2026-12-21)

These options change only how inference is executed, not the frozen protocol above. Batched windows are stitched in the same order as single-window inference, and unit tests check that both paths return the same averaged logits in FP32.

- `scripts/eval.py --window-batch-size N` (default 4) runs up to N sliding windows per forward pass. If CUDA runs out of memory, the batch size is halved and the batch retried, down to 1.
- `scripts/eval.py --amp {auto,bf16,fp16,none}` (default `auto`) uses bf16 autocast on CUDA GPUs that support bf16, fp16 on other CUDA GPUs, and full precision on CPU. Results JSON files record the AMP mode and window batch size used. Day 1 clean baselines were scored in FP32 one window at a time; re-scored models should use the same AMP setting across the lineup, and any difference from the Day 1 FP32 numbers should be reported.
- `--max-samples`, `--sweep-max-images`, and `--subset-indices` evaluate a deterministic subset. The default is every image, which keeps the held-out sweep at 500 images x 5 conditions x 3 severities. Any subset used for reported numbers must be stated with the results.
- `--sweep-conditions` and `--sweep-severities` score part of the sweep so long runs can be split into chunks.
- `--skip-existing` exits without work when the output JSON already exists, so interrupted runs can be resumed.
- `--checkpoint` loads fine-tuned A2/A3/A4 weights (`best.pt`) saved by `scripts/train.py`.
- `--luminance-slices` reads the frozen BDD100K luminance slice file instead of recomputing slices.
- `--sweep-cache-dir <dir>` (added 2026-12-21) reads cached sweep images from `<dir>/<condition>_s<level>/<dataset_idx:05d>.png` (level 1, 3, 5) and writes missing ones as lossless PNGs. Cached pixels are bit-identical to freshly generated corruptions, so metrics are unchanged. `scripts/precache_weather_sweep.py` fills the cache in parallel on CPU. The cache records the sweep seed, split, and dataset size and refuses to load if they differ. `SWEEP_CACHE_DIR` passes the directory through `scripts/runpod/run_day2_eval.sh`.
- `--onnx-path <model.onnx>` (added 2026-12-21) scores an exported FP32, FP16, or INT8 ONNX model with ONNX Runtime using the same preprocessing, sliding windows (batch 1), and metrics as the PyTorch path.

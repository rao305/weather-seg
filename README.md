# WeatherSeg-B0

WeatherSeg-B0 is a lightweight 3.7M-parameter road segmentation model trained to handle degraded visibility, with optimized ONNX inference for GPU and CPU. It is a SegFormer-B0 fine-tuned on Cityscapes with synthetic adverse-weather augmentation and clean-to-weather distillation from a frozen SegFormer-B5 teacher. On a 1,500-frame synthetic weather sweep it outperforms the 23x larger SegFormer-B5 on adverse-weather road segmentation (92.02% vs 85.15% road IoU), and the robustness transfers zero-shot to real US night driving on BDD100K, which was never used for training.

![Cityscapes scene 27 from clear to severe fog: baseline SegFormer-B0 loses the road (road IoU 98.8% → 0.0%) while WeatherSeg-B0 keeps segmenting it (≈98%)](docs/figures/scene27_clear_to_severe_fog.gif)

## Visual demo

![Ground Truth, baseline SegFormer-B0, and WeatherSeg-B0 on a severe-fog Cityscapes frame and a real BDD100K night frame](docs/figures/showcase_before_after.jpg)

*Baseline SegFormer-B0 vs WeatherSeg-B0: in severe fog, road IoU goes from 0.0% to 98.3%; on a real US night frame, from 20.1% to 77.2%.*

![Human-labeled ground truth next to the WeatherSeg-B0 prediction on a severe-glare frame and a real BDD100K night frame](docs/figures/showcase_gt_fidelity.jpg)

*Ground truth vs WeatherSeg-B0: near-identical road segmentation through severe glare (98.4% road IoU) and on real US night driving (87.9%).*

The fog and glare frames are real Cityscapes dashcam images with synthetic weather applied; the night frames are unedited real BDD100K footage. More examples, including failure cases, are in the [interactive results viewer](viewer/index.html), a static page that runs locally over pre-rendered frames.

## Key results

| Benchmark | Baseline → WeatherSeg-B0 | Comparison baseline |
| --- | --- | --- |
| Synthetic weather road IoU | 71.51 → 92.02 (+20.51) | Released SegFormer-B0 (A1, 1,500 frames) |
| Real BDD100K low-light road IoU | 81.91 → 87.59 (+5.69) | Released SegFormer-B0 (A1, 200 darkest frames) |
| Full-frame CPU inference | 3.08x faster (ONNX INT8) | PyTorch FP32 on 4-thread Xeon |

See the [Full 7-Model Technical Report](docs/report.md) for all baselines (including SegFormer-B5, Mask2Former Swin-L, and EoMT-Large), FP16 GPU numbers, the quantization diagnosis, and the 11-gate scorecard.

## How it works

```mermaid
flowchart LR
    A["Weather augmentation<br/>fog, night, rain, snow, glare"] --> B["SegFormer-B0 fine-tuning with<br/>SegFormer-B5 clean-image distillation"]
    B --> C["ONNX FP16 / INT8<br/>optimization"]
```

Each training crop is paired with a weather-corrupted copy. The 3.7M-parameter student learns from the corrupted image, while a frozen 84.6M-parameter SegFormer-B5 teacher supplies soft targets from the clean image. Weather augmentation produced most of the robustness gain: A3, fine-tuned with weather augmentation, beats A2, fine-tuned without it, by +11.48 sweep mean mIoU. Teacher distillation adds only +0.13 more on the sweep, but gives consistent real-world night gains, raising BDD100K low-light road IoU from 86.89 (A3) to 87.59 (WeatherSeg-B0). The trained model is exported to ONNX FP16 (7.31 MB) for GPU and dynamic INT8 (7.54 MB) for CPU.

## Reproduce and explore

```bash
python3 -m http.server --directory viewer 8000
# open http://localhost:8000/
```

- [Full Technical Report & Training Guide](docs/report.md)
- [Frozen Evaluation Protocol](docs/protocol.md)
- [Source Code](src/weather_seg/), [Scripts](scripts/), and [Tests](tests/)
- [Contributing](CONTRIBUTING.md)

## Limitations

- Synthetic weather corruptions are not a substitute for real adverse-weather camera footage.
- Much larger pretrained models (e.g., 85M–319M params) still lead on overall zero-shot BDD100K accuracy.
- Overall BDD100K road IoU gain (+2.26) missed the frozen +3.0-point Gate G2 target (though low-light road IoU exceeded it at +5.69).

# Viewer sample frames

`manifest.json` lists the qualitative frames shown by the static viewer. All paths are relative to this directory, and `viewer/app.js` converts the manifest into scenes.

- `sweep/`: 3 Cityscapes val scenes (indices 27, 110, 455), each with the clean frame plus fog, night, rain, snow, and glare at severities 1, 3, and 5 (16 frames per scene). Each frame directory holds the input image (`rgb.jpg`) and colour overlays of the ground truth (`gt.png`) and the A1 and WeatherSeg-B0 (A4) predictions (`a1.png`, `a4.png`). These drive the comparison slider and the condition and severity controls.
- `bdd100k/`: 7 real BDD100K val frames, 4 low-light frames where WeatherSeg-B0 beats A1 by a wide margin on road IoU and 3 daytime failure cases where WeatherSeg-B0 is worse than A1. Each holds the same four files. These fill the failure gallery.

Each manifest entry records per-frame road IoU and mIoU for A1 and WeatherSeg-B0. Overlays are palette PNGs blended at alpha 0.55. Frames were rendered by `scripts/render_viewer_samples.py`.

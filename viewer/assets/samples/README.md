# Viewer sample scenes

`manifest.json` lists the qualitative scenes shown by the static viewer. Image paths are relative to this directory. Example scene:

```json
{
  "id": "cs_frankfurt_000",
  "title": "Frankfurt, evening",
  "dataset": "cityscapes",
  "frames": {
    "clean": {
      "image": "cs_frankfurt_000_clean.webp",
      "ground_truth": "cs_frankfurt_000_clean_gt.png",
      "predictions": {"A1": "cs_frankfurt_000_clean_A1.png", "A4": "cs_frankfurt_000_clean_A4.png"},
      "errors": {"A1": "cs_frankfurt_000_clean_A1_err.png", "A4": "cs_frankfurt_000_clean_A4_err.png"},
      "metrics": {"A1": {"miou": 0.0, "road_iou": 0.0}, "A4": {"miou": 0.0, "road_iou": 0.0}}
    },
    "fog": {"1": {}, "3": {}, "5": {}}
  }
}
```

- `dataset` is `cityscapes` (supports the condition and severity slider) or `bdd100k`.
- Cityscapes scenes may add `fog`, `night`, `rain`, `snow`, and `glare` entries keyed by severity `1`, `3`, `5` (or `mild`, `moderate`, `severe`).
- BDD100K scenes use a single `clean` frame and may set `slice` (`low_light` or `daytime`).
- `gallery` is `win` for BDD100K low-light wins, `failure` for failure cases, or omitted. `note` is shown under the scene and in the gallery card.
- `errors` is optional; the error view falls back to the prediction overlay when it is absent.
- Prediction and ground-truth overlays are colour images in the Cityscapes palette, drawn over the input at the chosen opacity.

The manifest currently holds no scenes; the viewer shows a fallback message until samples are rendered.

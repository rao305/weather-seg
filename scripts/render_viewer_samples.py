#!/usr/bin/env python3
"""Render compact static assets for the weather-seg viewer (protocol Gate G10).

Writes two sets into --output-dir (default viewer/assets/samples):

* sweep/: 3 Cityscapes val scenes x (clean + 5 conditions x 3 severities) with the
  input image (rgb.jpg), and colorized overlays of the ground truth (gt.png) and
  the A1 / A4 predictions (a1.png, a4.png). Drives the comparison and severity sliders.
* bdd100k/: 6-8 real BDD100K val frames chosen from per-image road IoU deltas,
  mixing low-light frames where A4 beats A1 strongly and honest A4 failure cases.

manifest.json records every asset with per-image road IoU and mIoU for A1 and A4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from weather_seg.augment import SWEEP_CONDITIONS
from weather_seg.augment.sweep_cache import load_or_generate_sweep_image
from weather_seg.data import BDD100KDataset, CityscapesDataset
from weather_seg.data.bdd100k import compute_mean_luminance
from weather_seg.data.cityscapes import IGNORE_INDEX, NUM_CLASSES
from weather_seg.eval import ConfusionMatrixMetrics, sliding_window_inference

SWEEP_SEVERITIES: tuple[str, ...] = ("mild", "moderate", "severe")
SEVERITY_LEVELS: dict[str, int] = {"clean": 0, "mild": 1, "moderate": 3, "severe": 5}

# Official Cityscapes colors indexed by trainId 0..18.
CITYSCAPES_PALETTE: tuple[tuple[int, int, int], ...] = (
    (128, 64, 128),
    (244, 35, 232),
    (70, 70, 70),
    (102, 102, 156),
    (190, 153, 153),
    (153, 153, 153),
    (250, 170, 30),
    (220, 220, 0),
    (107, 142, 35),
    (152, 251, 152),
    (70, 130, 180),
    (220, 20, 60),
    (255, 0, 0),
    (0, 0, 142),
    (0, 0, 70),
    (0, 60, 100),
    (0, 80, 100),
    (0, 0, 230),
    (119, 11, 32),
)
IGNORE_COLOR: tuple[int, int, int] = (0, 0, 0)


def colorize_train_ids(labels: np.ndarray) -> np.ndarray:
    """Map an HxW trainId label map to an HxWx3 uint8 Cityscapes color image."""
    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError(f"Expected HxW label map, got shape {lab.shape}")
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[:NUM_CLASSES] = np.asarray(CITYSCAPES_PALETTE, dtype=np.uint8)
    palette[IGNORE_INDEX] = IGNORE_COLOR
    return palette[lab.astype(np.int64).clip(0, 255)]


def blend_overlay(image: np.ndarray, labels: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend colorized labels over an RGB image; ignore pixels keep the raw image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    img = np.asarray(image, dtype=np.float32)
    colors = colorize_train_ids(labels).astype(np.float32)
    blended = (1.0 - alpha) * img + alpha * colors
    ignore = np.asarray(labels) == IGNORE_INDEX
    blended[ignore] = img[ignore]
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def resize_rgb(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
    return np.asarray(pil.resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)


def resize_labels(labels: np.ndarray, width: int, height: int) -> np.ndarray:
    pil = Image.fromarray(np.asarray(labels, dtype=np.uint8), mode="L")
    return np.asarray(pil.resize((width, height), Image.Resampling.NEAREST), dtype=np.uint8)


def target_size(shape: tuple[int, ...], width: int) -> tuple[int, int]:
    """Output (width, height) keeping aspect ratio; portrait frames stay portrait."""
    h, w = int(shape[0]), int(shape[1])
    if h > w:
        return max(1, round(width * w / h)), width
    return width, max(1, round(width * h / w))


def per_image_metrics(pred: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    metrics = ConfusionMatrixMetrics()
    metrics.update(pred, mask)
    res = metrics.compute()
    return {"road_iou": float(res["road_iou"]), "miou": float(res["miou"])}


def save_rgb_jpg(path: Path, image: np.ndarray, quality: int = 88) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(path, format="JPEG", quality=quality, optimize=True)


def save_overlay_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Palette PNGs keep the committed viewer assets small; the blend uses at most
    # 19 overlay colors, so 256-color quantization stays visually lossless.
    quantized = Image.fromarray(image, mode="RGB").quantize(
        colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    quantized.save(path, format="PNG", optimize=True)


def select_sweep_scenes(ds: CityscapesDataset, count: int = 3) -> list[int]:
    """Pick scenes spread across the luminance range (bright, mid, and dark scenes)."""
    luma = [(compute_mean_luminance(ds[i].image), i) for i in range(len(ds))]
    luma.sort()
    if count >= len(luma):
        return sorted(i for _, i in luma)
    picks = [luma[int(round(q * (len(luma) - 1)))][1] for q in np.linspace(0.1, 0.9, count)]
    return sorted(dict.fromkeys(picks))


def select_bdd_gallery(
    records: list[dict[str, Any]],
    num_wins: int = 4,
    num_failures: int = 3,
) -> list[dict[str, Any]]:
    """Choose low-light A4 wins and honest A4 failure cases from per-image deltas.

    Wins: low-light frames with the largest A4 - A1 road IoU gain (gain > 0).
    Failures: frames with the lowest A4 road IoU, preferring ones where A4 trails A1.
    """
    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    low = [r for r in records if r["slice"] == "low_light"]
    wins = sorted(low, key=lambda r: r["a4"]["road_iou"] - r["a1"]["road_iou"], reverse=True)
    for rec in wins:
        if len([c for c in chosen if c["category"] == "low_light_win"]) >= num_wins:
            break
        if rec["a4"]["road_iou"] - rec["a1"]["road_iou"] <= 0:
            break
        chosen.append({**rec, "category": "low_light_win"})
        used.add(rec["image_id"])
    if len(chosen) < num_wins:
        rest = sorted(
            records, key=lambda r: r["a4"]["road_iou"] - r["a1"]["road_iou"], reverse=True
        )
        for rec in rest:
            if len([c for c in chosen if c["category"] == "low_light_win"]) >= num_wins:
                break
            if rec["image_id"] not in used and rec["a4"]["road_iou"] > rec["a1"]["road_iou"]:
                chosen.append({**rec, "category": "low_light_win"})
                used.add(rec["image_id"])

    failures = sorted(
        (r for r in records if r["image_id"] not in used),
        key=lambda r: (r["a4"]["road_iou"] >= r["a1"]["road_iou"], r["a4"]["road_iou"]),
    )
    for rec in failures[:num_failures]:
        chosen.append({**rec, "category": "a4_failure"})
    return chosen


def failure_note(rec: dict[str, Any]) -> str:
    delta = rec["a4"]["road_iou"] - rec["a1"]["road_iou"]
    light = "low-light" if rec["slice"] == "low_light" else "daytime"
    if rec["category"] == "low_light_win":
        return (
            f"{light.capitalize()} frame where WeatherSeg-B0 road IoU is {delta:+.1f} points vs A1 "
            f"({rec['a4']['road_iou']:.1f} vs {rec['a1']['road_iou']:.1f})."
        )
    if delta < 0:
        return (
            f"Failure case: WeatherSeg-B0 road IoU is {rec['a4']['road_iou']:.1f}, "
            f"{-delta:.1f} points below A1 on this {light} frame."
        )
    return (
        f"Failure case: WeatherSeg-B0 road IoU stays low at {rec['a4']['road_iou']:.1f} "
        f"on this {light} frame (A1: {rec['a1']['road_iou']:.1f})."
    )


class Predictor:
    """Loads a PyTorch model lazily and runs the frozen sliding-window protocol."""

    def __init__(self, model_key: str, checkpoint: str | None, device: str, window_batch: int):
        self.model_key = model_key
        self.checkpoint = checkpoint
        self.device = device
        self.window_batch = window_batch
        self._wrapper: Any = None

    def _load(self) -> Any:
        if self._wrapper is None:
            from weather_seg.models import load_checkpoint_into_wrapper, load_segmentation_model

            wrapper = load_segmentation_model(self.model_key, device=self.device)
            if self.checkpoint:
                load_checkpoint_into_wrapper(wrapper, self.checkpoint, map_location=self.device)
            self._wrapper = wrapper.eval()
        return self._wrapper

    def predict(self, image: np.ndarray) -> np.ndarray:
        import torch

        wrapper = self._load()
        device_type = "cuda" if self.device.startswith("cuda") else "cpu"
        amp = None
        if device_type == "cuda":
            amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        def run(crops: list[np.ndarray]) -> np.ndarray:
            from weather_seg.models import normalize_rgb_to_tensor

            batch = torch.cat([normalize_rgb_to_tensor(c) for c in crops], dim=0).to(self.device)
            with (
                torch.inference_mode(),
                torch.amp.autocast(
                    device_type=device_type,
                    dtype=amp or torch.float32,
                    enabled=amp is not None,
                ),
            ):
                return wrapper.predict_logits(batch).float().cpu().numpy()

        logits = sliding_window_inference(
            image,
            lambda crop: run([crop])[0],
            window_size=1024,
            stride=768,
            predict_batch_logits=run,
            window_batch_size=self.window_batch,
        )
        return np.argmax(logits, axis=0).astype(np.uint8)


def write_sample_assets(
    out_dir: Path,
    rel_dir: str,
    image: np.ndarray,
    mask: np.ndarray,
    pred_a1: np.ndarray,
    pred_a4: np.ndarray,
    width: int,
    overlay_alpha: float,
) -> dict[str, str]:
    out_w, out_h = target_size(image.shape, width)
    rgb = resize_rgb(image, out_w, out_h)
    files = {
        "rgb": f"{rel_dir}/rgb.jpg",
        "gt": f"{rel_dir}/gt.png",
        "a1": f"{rel_dir}/a1.png",
        "a4": f"{rel_dir}/a4.png",
    }
    save_rgb_jpg(out_dir / files["rgb"], rgb)
    for key, labels in (("gt", mask), ("a1", pred_a1), ("a4", pred_a4)):
        small = resize_labels(labels, out_w, out_h)
        save_overlay_png(out_dir / files[key], blend_overlay(rgb, small, overlay_alpha))
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cityscapes-dir", type=Path, required=True)
    parser.add_argument("--bdd100k-dir", type=Path, default=None)
    parser.add_argument("--a4-checkpoint", type=Path, required=True)
    parser.add_argument("--a1-checkpoint", type=Path, default=None, help="Default: released B0.")
    parser.add_argument("--output-dir", type=Path, default=Path("viewer/assets/samples"))
    parser.add_argument("--sweep-cache-dir", type=Path, default=None)
    parser.add_argument("--sweep-seed", type=int, default=2026)
    parser.add_argument("--num-scenes", type=int, default=3)
    parser.add_argument(
        "--scene-indices",
        type=int,
        nargs="+",
        default=None,
        help="Explicit Cityscapes val indices.",
    )
    parser.add_argument("--bdd-candidates", type=int, default=200)
    parser.add_argument("--bdd-wins", type=int, default=4)
    parser.add_argument("--bdd-failures", type=int, default=3)
    parser.add_argument("--luminance-slices", type=Path, default=None)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--overlay-alpha", type=float, default=0.55)
    parser.add_argument("--window-batch-size", type=int, default=4)
    parser.add_argument("--sets", nargs="+", choices=("sweep", "bdd100k"), default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import torch

    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sets = args.sets or (["sweep", "bdd100k"] if args.bdd100k_dir else ["sweep"])
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    a1 = Predictor(
        "segformer_b0",
        str(args.a1_checkpoint) if args.a1_checkpoint else None,
        device,
        args.window_batch_size,
    )
    a4 = Predictor("segformer_b0", str(args.a4_checkpoint), device, args.window_batch_size)

    manifest_path = out_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "schema_version": 1,
            "image_width": args.width,
            "overlay_alpha": args.overlay_alpha,
            "conditions": list(SWEEP_CONDITIONS),
            "severities": [
                {"name": s, "level": SEVERITY_LEVELS[s]} for s in ("clean", *SWEEP_SEVERITIES)
            ],
            "models": {
                "a1": "A1 released SegFormer-B0",
                "a4": "WeatherSeg-B0 (A4 weather aug + distillation)",
            },
        }
    )

    if "sweep" in sets:
        ds = CityscapesDataset(root=args.cityscapes_dir, split="validation")
        scenes = args.scene_indices or select_sweep_scenes(ds, args.num_scenes)
        entries: list[dict[str, Any]] = []
        for idx in scenes:
            sample = ds[idx]
            variants: list[tuple[str, str, np.ndarray]] = [("clean", "clean", sample.image)]
            for cond in SWEEP_CONDITIONS:
                for sev in SWEEP_SEVERITIES:
                    corrupted = load_or_generate_sweep_image(
                        sample.image,
                        condition=cond,
                        severity=sev,
                        seed=args.sweep_seed + idx,
                        sample_idx=idx,
                        cache_dir=args.sweep_cache_dir,
                    )
                    variants.append((cond, sev, corrupted))
            for cond, sev, image in variants:
                pred_a1 = a1.predict(image)
                pred_a4 = a4.predict(image)
                rel = f"sweep/scene{idx:05d}/{cond}_s{SEVERITY_LEVELS[sev]}"
                files = write_sample_assets(
                    out_dir,
                    rel,
                    image,
                    sample.mask,
                    pred_a1,
                    pred_a4,
                    args.width,
                    args.overlay_alpha,
                )
                entries.append(
                    {
                        "scene_index": idx,
                        "image_id": sample.image_id,
                        "condition": cond,
                        "severity": sev,
                        "severity_level": SEVERITY_LEVELS[sev],
                        "files": files,
                        "metrics": {
                            "a1": per_image_metrics(pred_a1, sample.mask),
                            "a4": per_image_metrics(pred_a4, sample.mask),
                        },
                    }
                )
            print(f"Rendered sweep scene {idx} ({sample.image_id}): {len(variants)} variants")
        manifest["sweep"] = {"scenes": list(scenes), "samples": entries}

    if "bdd100k" in sets:
        if args.bdd100k_dir is None:
            raise ValueError("--bdd100k-dir is required for the bdd100k set")
        from weather_seg.data import build_luminance_slices

        bdd = BDD100KDataset(root=args.bdd100k_dir, split="val")
        if args.luminance_slices is not None:
            frozen = json.loads(args.luminance_slices.read_text(encoding="utf-8"))
            slice_by_id = frozen["slice_by_id"]
        else:
            luma = {bdd[i].image_id: compute_mean_luminance(bdd[i].image) for i in range(len(bdd))}
            slice_by_id = build_luminance_slices(luma, low_light_fraction=0.20)["slice_by_id"]
        positions = np.linspace(0, len(bdd) - 1, num=min(args.bdd_candidates, len(bdd)))
        candidates = sorted({int(round(p)) for p in positions})
        records: list[dict[str, Any]] = []
        cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for n, idx in enumerate(candidates, start=1):
            sample = bdd[idx]
            pred_a1 = a1.predict(sample.image)
            pred_a4 = a4.predict(sample.image)
            cache[idx] = (pred_a1, pred_a4)
            records.append(
                {
                    "index": idx,
                    "image_id": sample.image_id,
                    "slice": slice_by_id[sample.image_id],
                    "a1": per_image_metrics(pred_a1, sample.mask),
                    "a4": per_image_metrics(pred_a4, sample.mask),
                }
            )
            if n % 25 == 0:
                print(f"Scored {n}/{len(candidates)} BDD100K candidates")
        gallery = select_bdd_gallery(records, args.bdd_wins, args.bdd_failures)
        bdd_entries: list[dict[str, Any]] = []
        for rec in gallery:
            sample = bdd[rec["index"]]
            pred_a1, pred_a4 = cache[rec["index"]]
            rel = f"bdd100k/{rec['category']}_{rec['index']:05d}"
            files = write_sample_assets(
                out_dir,
                rel,
                sample.image,
                sample.mask,
                pred_a1,
                pred_a4,
                args.width,
                args.overlay_alpha,
            )
            bdd_entries.append(
                {
                    "index": rec["index"],
                    "image_id": rec["image_id"],
                    "slice": rec["slice"],
                    "category": rec["category"],
                    "note": failure_note(rec),
                    "files": files,
                    "metrics": {"a1": rec["a1"], "a4": rec["a4"]},
                    "road_iou_delta_a4_minus_a1": round(
                        rec["a4"]["road_iou"] - rec["a1"]["road_iou"], 4
                    ),
                }
            )
        manifest["bdd100k"] = {
            "num_candidates_scored": len(candidates),
            "samples": bdd_entries,
        }
        print(f"Rendered {len(bdd_entries)} BDD100K gallery frames")

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(f"Wrote {manifest_path} ({total / 1e6:.2f} MB total in {out_dir})")


if __name__ == "__main__":
    main()

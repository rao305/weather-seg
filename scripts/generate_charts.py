#!/usr/bin/env python3
"""Render result figures from viewer/data/results.json (written by build_results_bundle.py).

Writes 300 DPI PNG and SVG copies of each figure to ``docs/figures/`` and
``viewer/assets/charts/``. Figures only plot values present in the bundle;
models whose results have not landed yet are listed as pending, never imputed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = ["A1", "A2", "A3", "A4", "segformer_b5", "mask2former_swin_l", "eomt_large"]
ABLATIONS = ["A1", "A2", "A3", "A4"]
CONDITIONS = ["fog", "night", "rain", "snow", "glare"]
SEVERITIES = ["mild", "moderate", "severe"]

# Palette chosen to stay legible on both dark slate and white backgrounds.
COLORS = {
    "A1": "#8b9bb4",
    "A2": "#5aa9e6",
    "A3": "#3ecfb2",
    "A4": "#ffb020",
    "segformer_b5": "#b58cff",
    "mask2former_swin_l": "#ff6b8b",
    "eomt_large": "#7bd389",
}
GRID = "#8a94a6"
TEXT = "#1f2937"
MUTED = "#6b7280"


def _style() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.alpha": 0.35,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "svg.fonttype": "none",
        }
    )
    return plt


DISPLAY_NAMES = {"A4": "WeatherSeg-B0"}


def _display(mid: str) -> str:
    """Display name for an ablation or baseline ID (A4 is shown as WeatherSeg-B0)."""
    return DISPLAY_NAMES.get(mid, mid)


def _models(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["id"]: m for m in bundle["models"]}


def _get(model: dict[str, Any], *path: str) -> float | None:
    node: Any = model
    for key in path:
        if not isinstance(node, dict) or node.get(key) is None:
            return None
        node = node[key]
    return float(node) if isinstance(node, (int, float)) else None


def _save(fig: Any, name: str, out_dirs: list[Path]) -> list[Path]:
    written = []
    for directory in out_dirs:
        directory.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg"):
            path = directory / f"{name}.{ext}"
            if ext == "svg":
                # Drop the generator metadata so figures carry no tool attribution.
                fig.savefig(path, bbox_inches="tight", metadata={"Date": None, "Creator": None})
            else:
                fig.savefig(path, dpi=300, bbox_inches="tight", metadata={"Software": None})
            written.append(path)
    return written


def _sweep_n(bundle: dict[str, Any]) -> str:
    sizes = bundle.get("protocol", {}).get("sweep_images_per_cell") or []
    return ", ".join(str(n) for n in sizes)


def pareto_bdd100k(plt: Any, bundle: dict[str, Any], out_dirs: list[Path]) -> list[Path]:
    models = _models(bundle)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    panels = [
        (axes[0], ("bdd100k", "overall", "miou"), "Zero-shot BDD100K val: overall mIoU"),
        (
            axes[1],
            ("bdd100k", "low_light", "road_iou"),
            "BDD100K low-light (darkest 20%): road IoU",
        ),
    ]
    for ax, path, title in panels:
        missing = []
        for mid in MODEL_ORDER:
            m = models.get(mid)
            if not m:
                continue
            x, y = m.get("params"), _get(m, *path)
            if x is None or y is None:
                missing.append(_display(mid) if mid == "A4" else m["short"])
                continue
            highlight = mid == "A4"
            ax.scatter(
                x / 1e6,
                y,
                s=300 if highlight else 120,
                color=COLORS[mid],
                edgecolor="#111827" if highlight else "white",
                linewidth=1.4 if highlight else 0.8,
                marker="*" if highlight else "o",
                zorder=4 if highlight else 3,
            )
            # A1-A4 share a parameter count, so fan their labels out vertically.
            # WeatherSeg-B0 is longer than "A4", so it sits above-right of its star.
            offsets = {"A1": (10, -12), "A2": (-12, -4), "A3": (-12, 2), "A4": (10, 11)}
            dx, dy = offsets.get(mid, (9, -4))
            ax.annotate(
                _display(mid) if mid == "A4" else m["short"],
                (x / 1e6, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9.5,
                fontweight="bold" if highlight else "normal",
                ha="center" if dx == 0 else ("right" if dx < 0 else "left"),
                va="center" if dx != 0 else "top",
            )
        ax.set_xscale("log")
        ax.set_xlim(2.2, 700)
        ax.set_xlabel("Parameters (millions, log scale)")
        ax.set_ylabel("IoU (%)")
        ax.set_title(title)
        ax.grid(True, which="major")
        if missing:
            ax.text(
                0.99,
                0.02,
                "Pending: " + ", ".join(missing),
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.5,
                style="italic",
                color=MUTED,
            )

    a1, a4 = models.get("A1"), models.get("A4")
    if a1 and a4 and a4.get("params"):
        pairs = (
            (axes[0], ("bdd100k", "overall", "miou"), "mIoU"),
            (axes[1], ("bdd100k", "low_light", "road_iou"), "road IoU"),
        )
        for ax, path, label in pairs:
            base, best = _get(a1, *path), _get(a4, *path)
            if base is None or best is None:
                continue
            xm = a4["params"] / 1e6
            ax.annotate(
                "",
                xy=(xm, best),
                xytext=(xm, base),
                arrowprops={
                    "arrowstyle": "->",
                    "color": COLORS["A4"],
                    "lw": 1.3,
                    "shrinkA": 6,
                    "shrinkB": 11,
                },
            )
            ax.text(
                0.04,
                0.95,
                f"WeatherSeg-B0 vs A1: {best - base:+.2f} {label}\nat {xm:.1f}M params",
                transform=ax.transAxes,
                va="top",
                fontsize=9.5,
                bbox={"boxstyle": "round,pad=0.35", "fc": "none", "ec": COLORS["A4"]},
            )
    fig.suptitle("Accuracy vs. model size on zero-shot BDD100K", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    written = _save(fig, "pareto_bdd100k", out_dirs)
    plt.close(fig)
    return written


def ablation_progression(plt: Any, bundle: dict[str, Any], out_dirs: list[Path]) -> list[Path]:
    import numpy as np

    models = _models(bundle)
    metrics = [
        ("Clean Cityscapes\nval mIoU", ("clean_cityscapes", "miou")),
        ("BDD100K overall\nmIoU", ("bdd100k", "overall", "miou")),
        ("BDD100K low-light\nroad IoU", ("bdd100k", "low_light", "road_iou")),
        ("Synthetic sweep\nmean mIoU", ("weather_sweep", "mean_miou")),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    width = 0.2
    x = np.arange(len(metrics))
    pending: list[str] = []
    for i, mid in enumerate(ABLATIONS):
        m = models[mid]
        for j, (label, path) in enumerate(metrics):
            pos = x[j] + (i - 1.5) * width
            value = _get(m, *path)
            if value is None:
                pending.append(f"{_display(mid)} {label.splitlines()[0].lower()}")
                ax.text(
                    pos,
                    1.5,
                    "pending",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color=MUTED,
                )
                continue
            ax.bar(
                pos,
                value,
                width=width * 0.92,
                color=COLORS[mid],
                edgecolor="#111827" if mid == "A4" else "none",
                linewidth=0.8,
                label=m["label"] if j == 0 else None,
                zorder=3,
            )
            ax.text(pos, value + 1.0, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([label for label, _ in metrics])
    ax.set_ylabel("IoU (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y")
    ax.set_title("Ablation progression: A1 to WeatherSeg-B0 (A4)", pad=30)
    n = _sweep_n(bundle)
    if n:
        ax.set_xlabel(f"Synthetic sweep scored on n={n} images per condition and severity")
    if pending:
        fig.text(
            0.99,
            -0.02,
            "Pending: " + ", ".join(pending),
            ha="right",
            fontsize=8,
            style="italic",
            color=MUTED,
        )
    fig.tight_layout()
    written = _save(fig, "ablation_progression", out_dirs)
    plt.close(fig)
    return written


def weather_severity_curves(plt: Any, bundle: dict[str, Any], out_dirs: list[Path]) -> list[Path]:
    models = _models(bundle)
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.8), sharey=True)
    xlabels = ["Clean", "Mild (1)", "Mod. (3)", "Severe (5)"]
    any_sweep = False
    for ax, cond in zip(axes, CONDITIONS, strict=True):
        missing = []
        for mid in MODEL_ORDER:
            m = models.get(mid)
            if not m:
                continue
            sweep = m.get("weather_sweep")
            ys = [_get(m, "clean_cityscapes", "miou")] + [
                _get(m, "weather_sweep", "conditions", cond, sev, "miou") for sev in SEVERITIES
            ]
            if not sweep or not sweep.get("complete") or any(v is None for v in ys):
                missing.append(_display(mid) if mid == "A4" else m["short"])
                continue
            any_sweep = True
            highlight = mid == "A4"
            ax.plot(
                range(4),
                ys,
                marker="o",
                markersize=6 if highlight else 4.5,
                linewidth=2.8 if highlight else 1.6,
                color=COLORS[mid],
                label=m["label"],
                linestyle="-" if mid in ABLATIONS else "--",
                zorder=4 if highlight else 3,
            )
        ax.set_xticks(range(4))
        ax.set_xticklabels(xlabels, fontsize=9)
        ax.set_title(cond.capitalize())
        ax.grid(True, axis="y")
        ax.set_ylim(0, 90)
        if missing:
            ax.text(
                0.5,
                0.03,
                "Pending: " + ", ".join(missing),
                transform=ax.transAxes,
                ha="center",
                fontsize=7.5,
                style="italic",
                color=MUTED,
            )
    axes[0].set_ylabel("mIoU (%)")
    handles: list[Any] = []
    labels: list[str] = []
    for ax in axes:
        h, lab = ax.get_legend_handles_labels()
        for hh, ll in zip(h, lab, strict=True):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    if handles:
        fig.legend(
            handles, labels, ncol=len(labels), loc="lower center", bbox_to_anchor=(0.5, -0.07)
        )
    n = _sweep_n(bundle)
    title = "Synthetic weather severity sweep" + (f" (n={n} Cityscapes val images)" if n else "")
    if not any_sweep:
        title += " - no sweep results yet"
    fig.suptitle(title, fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    written = _save(fig, "weather_severity_curves", out_dirs)
    plt.close(fig)
    return written


LATENCY_GROUPS = [
    (
        "GPU, batch 1",
        [("pytorch_gpu_fp32", "PyTorch FP32"), ("onnx_gpu_fp16", "ONNX Runtime FP16")],
    ),
    (
        "CPU, batch 1",
        [("pytorch_cpu_fp32", "PyTorch FP32"), ("onnx_cpu_int8", "ONNX Runtime INT8")],
    ),
]


def latency_tradeoff(plt: Any, bundle: dict[str, Any], out_dirs: list[Path]) -> list[Path]:
    import numpy as np
    from matplotlib.patches import Patch

    lat = bundle["efficiency"]["latency"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    bar_colors = ["#8b9bb4", "#ffb020"]
    for ax, (title, runs) in zip(axes, LATENCY_GROUPS, strict=True):
        width = 0.36
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        tops, fps_tops = [1.0], [1.0]
        for i, (key, _label) in enumerate(runs):
            entry = lat.get(key)
            if not entry or entry.get("p50_ms") is None:
                ax.text(
                    i,
                    0.04,
                    "pending",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    fontsize=9.5,
                    style="italic",
                    color=MUTED,
                )
                continue
            p50, p95 = entry["p50_ms"], entry.get("p95_ms")
            ax.bar(i - width / 2, p50, width, color=bar_colors[i], zorder=3)
            top = p95 if p95 is not None else p50
            if p95 is not None and p95 > p50:
                ax.errorbar(
                    i - width / 2,
                    p50,
                    yerr=[[0], [p95 - p50]],
                    color="#111827",
                    capsize=4,
                    lw=1,
                    zorder=4,
                )
            ax.text(
                i - width / 2, top * 1.02, f"{p50:.2f} ms", ha="center", va="bottom", fontsize=8.5
            )
            tops.append(top)
            if entry.get("fps") is not None:
                ax2.bar(
                    i + width / 2,
                    entry["fps"],
                    width,
                    color=bar_colors[i],
                    alpha=0.45,
                    hatch="//",
                    edgecolor="#374151",
                    zorder=3,
                )
                ax2.text(
                    i + width / 2,
                    entry["fps"] * 1.02,
                    f"{entry['fps']:.1f} FPS",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
                fps_tops.append(entry["fps"])
        ax.set_xticks(np.arange(len(runs)))
        ax.set_xticklabels([label for _, label in runs])
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_ylabel("Latency p50 (ms), whisker to p95")
        ax2.set_ylabel("FPS (1000 / p50)")
        ax.set_title(title)
        ax.grid(True, axis="y")
        ax.set_ylim(0, max(tops) * 1.18)
        ax2.set_ylim(0, max(fps_tops) * 1.18)
    axes[0].legend(
        handles=[
            Patch(facecolor="#9ca3af", label="Latency p50 (solid)"),
            Patch(facecolor="#9ca3af", alpha=0.45, hatch="//", label="FPS (hatched)"),
        ],
        loc="upper left",
        fontsize=8.5,
    )
    devices = sorted(
        {e["device"] for e in lat.values() if e and e.get("device")},
        key=lambda d: (d.startswith("CPU"), d),
    )
    subtitle = f" ({'; '.join(devices)})" if devices else ""
    fig.suptitle(
        "WeatherSeg-B0 latency: PyTorch vs ONNX Runtime, 1024x1024 window" + subtitle,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    written = _save(fig, "latency_tradeoff", out_dirs)
    plt.close(fig)
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bundle", type=Path, default=REPO_ROOT / "viewer" / "data" / "results.json"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        action="append",
        default=None,
        help="Output directory (repeatable). Defaults to docs/figures and viewer/assets/charts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.bundle.is_file():
        print(
            f"bundle not found: {args.bundle}; run scripts/build_results_bundle.py first",
            file=sys.stderr,
        )
        return 1
    try:
        plt = _style()
    except ImportError:
        print("matplotlib is required: uv pip install matplotlib", file=sys.stderr)
        return 1
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    out_dirs = args.out_dir or [
        REPO_ROOT / "docs" / "figures",
        REPO_ROOT / "viewer" / "assets" / "charts",
    ]
    written: list[Path] = []
    for fn in (pareto_bdd100k, ablation_progression, weather_severity_curves, latency_tradeoff):
        written.extend(fn(plt, bundle, out_dirs))
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

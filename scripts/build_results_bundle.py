#!/usr/bin/env python3
"""Aggregate evaluation, sweep, export, and latency results into viewer/data/results.json.

Reads the JSON files written by `scripts/eval.py`, `scripts/train.py`,
`scripts/export_onnx.py` and `scripts/bench_latency.py` and produces one
bundle that the static viewer and `scripts/generate_charts.py` consume.

Missing inputs are recorded as `null` and listed under `pending`; no metric
is ever filled in or estimated. Gates G0-G10 are evaluated from the loaded
numbers and report `pending` while any required input is absent, except when a
failed sub-condition already settles the gate.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1

CONDITIONS = ("fog", "night", "rain", "snow", "glare")
SEVERITIES = ("mild", "moderate", "severe")
SEVERITY_LEVELS = {"mild": 1, "moderate": 3, "severe": 5}

# Published clean Cityscapes val mIoU for the released checkpoints (G0 references).
PUBLISHED_CLEAN_MIOU = {
    "segformer_b0": (76.2, "SegFormer paper (arXiv:2105.15203), Table 1, Cityscapes val"),
    "segformer_b5": (82.4, "SegFormer paper (arXiv:2105.15203), Table 1, Cityscapes val"),
    "mask2former_swin_l": (
        83.3,
        "Mask2Former model zoo, Cityscapes semantic, Swin-L (IN21k)",
    ),
    "eomt_large": (84.2, "EoMT paper (arXiv:2503.19108), Table 5, ViT-L, 1024"),
}

MODELS: list[dict[str, Any]] = [
    {
        "id": "A1",
        "label": "A1: Released SegFormer-B0",
        "short": "A1 B0",
        "family": "SegFormer",
        "base_model": "segformer_b0",
        "description": "Released nvidia/segformer-b0-finetuned-cityscapes-1024-1024, evaluated as-is.",
        "training": "None (released checkpoint)",
        "clean_files": ["day1/segformer_b0_cityscapes_clean.json"],
        "bdd_files": ["day2/bdd100k/A1_bdd100k_val.json"],
        "sweep_prefixes": ["A1"],
    },
    {
        "id": "A2",
        "label": "A2: B0 fine-tuned, no weather aug",
        "short": "A2",
        "family": "SegFormer",
        "base_model": "segformer_b0",
        "description": "SegFormer-B0 fine-tuned on Cityscapes train with standard augmentation only.",
        "training": "Cityscapes fine-tune, no adverse-weather augmentation",
        "clean_files": ["day2/A2_cityscapes_clean.json"],
        "bdd_files": ["day2/bdd100k/A2_bdd100k_val.json"],
        "sweep_prefixes": ["A2"],
        "train_files": ["day2/A2_train_metrics.json"],
    },
    {
        "id": "A3",
        "label": "A3: B0 fine-tuned + weather aug",
        "short": "A3",
        "family": "SegFormer",
        "base_model": "segformer_b0",
        "description": "SegFormer-B0 fine-tuned on Cityscapes train with adverse-weather augmentation.",
        "training": "Cityscapes fine-tune + adverse-weather augmentation",
        "clean_files": ["day2/A3_cityscapes_clean.json"],
        "bdd_files": ["day2/bdd100k/A3_bdd100k_val.json"],
        "sweep_prefixes": ["A3"],
        "train_files": ["day2/A3_train_metrics.json"],
    },
    {
        "id": "A4",
        "label": "WeatherSeg-B0 (A4): weather aug + B5 distillation",
        "short": "WeatherSeg-B0",
        "family": "SegFormer",
        "base_model": "segformer_b0",
        "description": (
            "SegFormer-B0 fine-tuned with adverse-weather augmentation and clean-to-weather "
            "logit distillation from a frozen SegFormer-B5 teacher."
        ),
        "training": "Cityscapes fine-tune + adverse-weather augmentation + B5 distillation",
        "clean_files": ["day2/A4_cityscapes_clean.json"],
        "bdd_files": ["day2/bdd100k/A4_bdd100k_val.json"],
        "sweep_prefixes": ["A4"],
        "train_files": ["day2/A4_train_metrics.json"],
    },
    {
        "id": "segformer_b5",
        "label": "SegFormer-B5",
        "short": "B5",
        "family": "SegFormer",
        "base_model": "segformer_b5",
        "description": "Released nvidia/segformer-b5-finetuned-cityscapes-1024-1024 (WeatherSeg-B0's teacher).",
        "training": "None (released checkpoint)",
        "clean_files": ["day1/segformer_b5_cityscapes_clean.json"],
        "bdd_files": ["day2/bdd100k/segformer_b5_bdd100k_val.json"],
        "sweep_prefixes": ["segformer_b5", "B5"],
    },
    {
        "id": "mask2former_swin_l",
        "label": "Mask2Former Swin-L",
        "short": "M2F-L",
        "family": "Mask2Former",
        "base_model": "mask2former_swin_l",
        "description": "Released facebook/mask2former-swin-large-cityscapes-semantic, evaluated as-is.",
        "training": "None (released checkpoint)",
        "clean_files": ["day1/mask2former_swin_l_cityscapes_clean.json"],
        "bdd_files": ["day2/bdd100k/mask2former_swin_l_bdd100k_val.json"],
        "sweep_prefixes": ["mask2former_swin_l", "mask2former"],
    },
    {
        "id": "eomt_large",
        "label": "EoMT-Large",
        "short": "EoMT-L",
        "family": "EoMT",
        "base_model": "eomt_large",
        "description": "Released tue-mps/cityscapes_semantic_eomt_large_1024, evaluated as-is.",
        "training": "None (released checkpoint)",
        "clean_files": ["day1/eomt_large_cityscapes_clean.json"],
        "bdd_files": ["day2/bdd100k/eomt_large_bdd100k_val.json"],
        "sweep_prefixes": ["eomt_large", "eomt"],
    },
]

LATENCY_RUNS = {
    "pytorch_gpu_fp32": ["b0_pt_cuda_fp32.json", "b0_pt_gpu_fp32.json"],
    "pytorch_cpu_fp32": ["b0_pt_cpu_fp32.json"],
    "onnx_gpu_fp16": ["b0_ort_cuda_fp16.json", "b0_ort_gpu_fp16.json"],
    "onnx_cpu_int8": ["b0_ort_cpu_int8.json"],
    "onnx_cpu_fp32": ["b0_ort_cpu_fp32.json"],
    "onnx_gpu_fp32": ["b0_ort_cuda_fp32.json"],
}


def _load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return data


def _first(results_dir: Path, candidates: list[str]) -> tuple[dict[str, Any] | None, str | None]:
    for rel in candidates:
        data = _load(results_dir / rel)
        if data is not None:
            return data, rel
    return None, None


def _round(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _metric_block(block: dict[str, Any] | None) -> dict[str, Any] | None:
    if not block:
        return None
    return {
        "miou": _round(block.get("miou")),
        "road_iou": _round(block.get("road_iou")),
        "road_sidewalk_iou": _round(block.get("road_sidewalk_iou")),
        "num_images": block.get("num_images"),
    }


def robustness_drop(clean: float | None, adverse: float | None) -> dict[str, float] | None:
    if clean is None or adverse is None:
        return None
    absolute = clean - adverse
    relative = absolute / clean * 100.0 if clean > 0 else 0.0
    return {
        "clean_score": round(clean, 4),
        "adverse_score": round(adverse, 4),
        "absolute_drop": round(absolute, 4),
        "relative_drop_pct": round(relative, 4),
    }


def _find_sweep_file(results_dir: Path, prefixes: list[str]) -> tuple[Path | None, bool]:
    """Return the sweep JSON for a model and whether it covers all conditions and severities."""
    sweep_dir = results_dir / "day2" / "weather_sweep"
    if not sweep_dir.is_dir():
        return None, False
    matches: list[Path] = []
    for prefix in prefixes:
        pattern = re.compile(rf"^{re.escape(prefix)}_.*sweep.*\.json$", re.IGNORECASE)
        matches.extend(p for p in sweep_dir.glob("*.json") if pattern.match(p.name))
    matches = sorted(set(matches))
    if not matches:
        return None, False

    def is_full(path: Path) -> bool:
        sweep = (_load(path) or {}).get("sweep", {})
        return all(c in sweep and all(s in sweep[c] for s in SEVERITIES) for c in CONDITIONS)

    full = [p for p in matches if is_full(p)]
    pool = full or matches
    # Prefer the run with the most images, then the most recently written file.
    pool.sort(key=lambda p: ((_load(p) or {}).get("num_evaluated") or 0, p.stat().st_mtime))
    return pool[-1], bool(full)


def _sweep_block(path: Path | None, complete: bool, clean_miou: float | None, results_dir: Path):
    if path is None:
        return None
    data = _load(path) or {}
    sweep = data.get("sweep", {})
    conditions: dict[str, Any] = {}
    cell_mious: list[float] = []
    cell_roads: list[float] = []
    for cond in CONDITIONS:
        conditions[cond] = {}
        for sev in SEVERITIES:
            cell = _metric_block(sweep.get(cond, {}).get(sev))
            conditions[cond][sev] = cell
            if cell and cell["miou"] is not None:
                cell_mious.append(cell["miou"])
            if cell and cell.get("road_iou") is not None:
                cell_roads.append(cell["road_iou"])
        for key in ("miou", "road_iou"):
            present = [
                conditions[cond][s][key]
                for s in SEVERITIES
                if conditions[cond][s] and conditions[cond][s].get(key) is not None
            ]
            conditions[cond][f"mean_{key}"] = (
                round(sum(present) / len(present), 4) if len(present) == len(SEVERITIES) else None
            )
    mean = data.get("mean_sweep_miou")
    if mean is None and len(cell_mious) == len(CONDITIONS) * len(SEVERITIES):
        mean = sum(cell_mious) / len(cell_mious)
    mean = _round(mean) if complete else None
    return {
        "source": str(path.relative_to(results_dir)),
        "complete": complete,
        "num_images": data.get("num_evaluated"),
        "num_total": data.get("num_total"),
        "sweep_seed": data.get("sweep_seed"),
        "mean_miou": mean,
        "mean_road_iou": (
            round(sum(cell_roads) / len(cell_roads), 4)
            if complete and len(cell_roads) == len(CONDITIONS) * len(SEVERITIES)
            else None
        ),
        "conditions": conditions,
        "drop_vs_clean": robustness_drop(clean_miou, mean),
    }


def _training_block(results_dir: Path, files: list[str]) -> dict[str, Any] | None:
    data, rel = _first(results_dir, files)
    if data is None:
        return None
    history = [
        {"epoch": h.get("epoch"), "dev_miou": _round(h.get("dev_miou"))}
        for h in data.get("history", [])
        if isinstance(h, dict)
    ]
    return {
        "source": rel,
        "ablation": data.get("ablation"),
        "epochs": data.get("epochs"),
        "best_dev_miou": _round(data.get("best_dev_miou")),
        "history": history,
    }


def collect_models(results_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    models: list[dict[str, Any]] = []
    sources: list[str] = []
    for spec in MODELS:
        clean_raw, clean_src = _first(results_dir, spec["clean_files"])
        bdd_raw, bdd_src = _first(results_dir, spec["bdd_files"])
        sweep_path, sweep_complete = _find_sweep_file(results_dir, spec["sweep_prefixes"])
        sources.extend(s for s in (clean_src, bdd_src) if s)
        if sweep_path is not None:
            sources.append(str(sweep_path.relative_to(results_dir)))

        clean = _metric_block(clean_raw.get("metrics")) if clean_raw else None
        if clean is not None and clean_raw is not None:
            clean["source"] = clean_src
            clean["amp"] = (clean_raw.get("inference") or {}).get("amp", "fp32")

        bdd = None
        if bdd_raw:
            m = bdd_raw.get("metrics", {})
            bdd = {
                "overall": _metric_block(m.get("overall")),
                "low_light": _metric_block(m.get("low_light")),
                "daytime": _metric_block(m.get("daytime")),
                "source": bdd_src,
            }

        params = None
        for raw in (clean_raw, bdd_raw):
            if raw and raw.get("param_count"):
                params = int(raw["param_count"])
                break

        clean_miou = clean["miou"] if clean else None
        sweep = _sweep_block(sweep_path, sweep_complete, clean_miou, results_dir)
        bdd_miou = bdd["overall"]["miou"] if bdd and bdd["overall"] else None
        models.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "family": spec["family"],
                "base_model": spec["base_model"],
                "description": spec["description"],
                "training": spec["training"],
                "params": params,
                "clean_cityscapes": clean,
                "bdd100k": bdd,
                "weather_sweep": sweep,
                "weather_sweep_drop": sweep["drop_vs_clean"] if sweep else None,
                "bdd_shift_drop": robustness_drop(clean_miou, bdd_miou),
                "training_run": _training_block(results_dir, spec.get("train_files", [])),
            }
        )
    return models, sources


def _latency_scope(data: dict[str, Any], source: str) -> dict[str, Any]:
    hw = data.get("hardware") or {}
    device = hw.get("gpu_name")
    if device is None:
        cpu = hw.get("cpu_model")
        device = f"CPU ({cpu})" if cpu and cpu != "unknown" else hw.get("device")
    return {
        "source": source,
        "runtime": data.get("runtime"),
        "dtype": data.get("dtype"),
        "provider": data.get("provider"),
        "p50_ms": _round(data.get("p50_ms")),
        "p95_ms": _round(data.get("p95_ms")),
        "fps": _round(data.get("fps"), 2),
        "model_size_mb": _round(data.get("model_size_mb"), 3),
        "warmup_runs": data.get("warmup_runs"),
        "timed_runs": data.get("timed_runs"),
        "input_shape": data.get("input_shape"),
        "device": device,
        "num_threads": hw.get("num_threads"),
        "scope": data.get("scope"),
    }


def _latency_entry(data: dict[str, Any], source: str) -> dict[str, Any]:
    """Normalize a bench JSON. Newer bench files nest "window" and "full_frame" blocks."""
    if isinstance(data.get("window"), dict):
        entry = _latency_scope(data["window"], source)
        entry["runtime"] = entry["runtime"] or data.get("runtime")
        if isinstance(data.get("full_frame"), dict):
            entry["full_frame"] = _latency_scope(data["full_frame"], source)
        return entry
    return _latency_scope(data, source)


def manifest_scene_count(manifest: dict[str, Any] | None) -> int:
    """Count viewer scenes in either the legacy {"scenes": [...]} or the rendered manifest."""
    if not manifest:
        return 0
    scenes = manifest.get("scenes")
    if isinstance(scenes, list):
        return len(scenes)
    count = 0
    sweep = manifest.get("sweep")
    if isinstance(sweep, dict) and isinstance(sweep.get("scenes"), list):
        count += len(sweep["scenes"])
    bdd = manifest.get("bdd100k")
    if isinstance(bdd, dict) and isinstance(bdd.get("samples"), list):
        count += len(bdd["samples"])
    return count


def collect_efficiency(results_dir: Path) -> tuple[dict[str, Any], list[str]]:
    day3 = results_dir / "day3"
    sources: list[str] = []
    search_dirs = [day3 / "bench", day3 / "onnx", day3, day3 / "eval"]

    def locate(names: list[str]) -> tuple[dict[str, Any] | None, str | None]:
        for directory in search_dirs:
            for name in names:
                data = _load(directory / name)
                if data is not None:
                    return data, str((directory / name).relative_to(results_dir))
        if day3.is_dir():
            for name in names:
                for hit in sorted(day3.rglob(name)):
                    data = _load(hit)
                    if data is not None:
                        return data, str(hit.relative_to(results_dir))
        return None, None

    latency: dict[str, Any] = {}
    for key, names in LATENCY_RUNS.items():
        data, src = locate(names)
        latency[key] = _latency_entry(data, src) if data and src else None
        if src:
            sources.append(src)

    export, export_src = locate(["export_summary.json"])
    if export_src:
        sources.append(export_src)
    export_sizes = (export or {}).get("size_mb") or {}
    sizes = {
        "fp32_mb": export_sizes.get("fp32"),
        "fp16_mb": (latency["onnx_gpu_fp16"] or {}).get("model_size_mb")
        or export_sizes.get("fp16"),
        "int8_mb": (latency["onnx_cpu_int8"] or {}).get("model_size_mb")
        or export_sizes.get("int8"),
        "onnx_cpu_fp32_mb": (latency["onnx_cpu_fp32"] or {}).get("model_size_mb"),
    }

    # Dataset-level accuracy of exported models, if later eval runs write them.
    parity_files = {
        "fp16_cityscapes": ["fp16_cityscapes_clean.json", "A4_fp16_cityscapes_clean.json"],
        "fp16_bdd100k": ["fp16_bdd100k_val.json", "A4_fp16_bdd100k_val.json"],
        "int8_cityscapes": ["int8_cityscapes_clean.json", "A4_int8_cityscapes_clean.json"],
        "int8_bdd100k": ["int8_bdd100k_val.json", "A4_int8_bdd100k_val.json"],
        "int8_sweep": ["int8_cityscapes_sweep_n100.json", "A4_int8_cityscapes_sweep_n100.json"],
        "fp32_sweep": ["fp32_cityscapes_sweep_n100.json"],
    }
    onnx_evals: dict[str, Any] = {}
    for key, names in parity_files.items():
        data, src = locate(names)
        onnx_evals[key] = {"source": src, "data": data} if data else None
        if src:
            sources.append(src)

    parity_json, parity_src = locate(["onnx_parity.json", "parity_metrics.json"])
    if parity_src:
        sources.append(parity_src)

    return {
        "model": "A4",
        "export_summary": (
            {
                "source": export_src,
                "logit_parity_cpu": export.get("parity_cpu"),
                "size_mb": export.get("size_mb"),
                "int8_quantization": export.get("int8_quantization"),
                "onnx_checker": export.get("onnx_checker"),
                "fp32_path": export.get("fp32_path"),
                "fp16_path": export.get("fp16_path"),
                "int8_path": export.get("int8_path"),
            }
            if export
            else None
        ),
        "sizes_mb": sizes,
        "latency": latency,
        "onnx_evals": onnx_evals,
        "parity_metrics": {"source": parity_src, **parity_json} if parity_json else None,
    }, sources


def _eval_metric(entry: dict[str, Any] | None, key: str = "miou") -> float | None:
    if not entry:
        return None
    data = entry["data"]
    metrics = data.get("metrics", data)
    if isinstance(metrics, dict) and "overall" in metrics:
        metrics = metrics["overall"]
    return _round(metrics.get(key)) if isinstance(metrics, dict) else None


def _parity_value(pm: dict[str, Any] | None, key: str, field: str = "miou") -> float | None:
    section = (pm or {}).get(key)
    if isinstance(section, dict) and section.get(field) is not None:
        return _round(section[field])
    return None


def _check(
    name: str, value: float | None, op: str, threshold: float, unit: str = "pts"
) -> dict[str, Any]:
    passed: bool | None
    if value is None:
        passed = None
    elif op == ">=":
        passed = value >= threshold
    elif op == ">":
        passed = value > threshold
    elif op == "<=":
        passed = value <= threshold
    elif op == "abs<=":
        passed = abs(value) <= threshold
    else:
        raise ValueError(op)
    return {
        "name": name,
        "value": _round(value),
        "op": op,
        "threshold": threshold,
        "unit": unit,
        "passed": passed,
    }


def _status(checks: list[dict[str, Any]]) -> str:
    if any(c["passed"] is False for c in checks):
        return "fail"
    if not checks or any(c["passed"] is None for c in checks):
        return "pending"
    return "pass"


def _gate(
    gid: str,
    title: str,
    checks: list[dict[str, Any]],
    detail: str,
    status: str | None = None,
) -> dict[str, Any]:
    return {
        "id": gid,
        "title": title,
        "status": status or _status(checks),
        "checks": checks,
        "detail": detail,
    }


def _fmt(value: float | None, signed: bool = False, digits: int = 2) -> str:
    if value is None:
        return "pending"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def evaluate_gates(
    models: list[dict[str, Any]],
    efficiency: dict[str, Any],
    manifest: dict[str, Any] | None,
    readme_text: str | None,
    viewer_present: bool | None,
) -> list[dict[str, Any]]:
    by_id = {m["id"]: m for m in models}

    def clean(mid: str) -> float | None:
        c = by_id[mid]["clean_cityscapes"]
        return c["miou"] if c else None

    def bdd(mid: str, slice_: str, key: str) -> float | None:
        b = by_id[mid]["bdd100k"]
        if not b or not b.get(slice_):
            return None
        return b[slice_][key]

    def sweep(mid: str) -> float | None:
        s = by_id[mid]["weather_sweep"]
        return s["mean_miou"] if s else None

    def rel_drop(mid: str, key: str) -> float | None:
        block = by_id[mid][key]
        return block["relative_drop_pct"] if block else None

    gates: list[dict[str, Any]] = []

    checks = []
    for key, (published, _src) in PUBLISHED_CLEAN_MIOU.items():
        mid = "A1" if key == "segformer_b0" else key
        checks.append(
            _check(
                f"{mid} clean mIoU minus published {published}",
                _diff(clean(mid), published),
                "abs<=",
                1.0,
            )
        )
    gates.append(
        _gate(
            "G0",
            "Protocol sanity: released checkpoints within 1.0 mIoU of published clean scores",
            checks,
            "; ".join(
                f"{c['name'].split(' clean')[0]} {_fmt(c['value'], signed=True)}" for c in checks
            ),
        )
    )

    gates.append(
        _gate(
            "G1",
            "Label handling: Cityscapes labelIds mapped to trainIds; BDD100K trainIds validated",
            [],
            "Covered by the loader unit tests in tests/test_data.py (run in CI), not by result JSONs.",
            status="manual",
        )
    )

    ll_road = _diff(bdd("A4", "low_light", "road_iou"), bdd("A1", "low_light", "road_iou"))
    ll_miou = _diff(bdd("A4", "low_light", "miou"), bdd("A1", "low_light", "miou"))
    checks = [
        _check(
            "BDD100K overall road IoU gain (A4 - A1)",
            _diff(bdd("A4", "overall", "road_iou"), bdd("A1", "overall", "road_iou")),
            ">=",
            3.0,
        ),
        _check(
            "BDD100K overall mIoU gain (A4 - A1)",
            _diff(bdd("A4", "overall", "miou"), bdd("A1", "overall", "miou")),
            ">=",
            2.0,
        ),
        _check("BDD100K low-light road IoU change (A4 - A1)", ll_road, ">=", 0.0),
        _check("BDD100K low-light mIoU change (A4 - A1)", ll_miou, ">=", 0.0),
        _check(
            "Mean synthetic sweep mIoU gain (A4 - A1)", _diff(sweep("A4"), sweep("A1")), ">=", 5.0
        ),
    ]
    detail = (
        f"BDD100K road IoU {_fmt(checks[0]['value'], True)} (target +3.0), "
        f"mIoU {_fmt(checks[1]['value'], True)} (target +2.0); "
        f"low-light road IoU {_fmt(ll_road, True)}, low-light mIoU {_fmt(ll_miou, True)}; "
        f"sweep mean {_fmt(checks[4]['value'], True)} (target +5.0)."
    )
    gates.append(_gate("G2", "Gain over released B0", checks, detail))

    checks = [
        _check("Sweep mean mIoU (A3 - A2)", _diff(sweep("A3"), sweep("A2")), ">", 0.0),
        _check("Sweep mean mIoU (A4 - A2)", _diff(sweep("A4"), sweep("A2")), ">", 0.0),
    ]
    reported = [
        f"{mid} {_fmt(bdd(mid, 'overall', 'miou'))}"
        for mid in ("A2", "A3", "A4")
        if bdd(mid, "overall", "miou") is not None
    ]
    detail = (
        f"A3 - A2 {_fmt(checks[0]['value'], True)}, A4 - A2 {_fmt(checks[1]['value'], True)} "
        f"sweep mean mIoU. BDD100K overall mIoU: {', '.join(reported) or 'pending'}."
    )
    gates.append(_gate("G3", "Weather augmentation matters", checks, detail))

    diff = _diff(clean("A4"), clean("A1"))
    checks = [_check("Clean Cityscapes mIoU (A4 - A1)", diff, ">=", -1.5)]
    gates.append(
        _gate(
            "G4",
            "Clean regression cap: A4 within 1.5 mIoU of A1 on clean Cityscapes val",
            checks,
            f"A4 {_fmt(clean('A4'))} vs A1 {_fmt(clean('A1'))}: {_fmt(diff, True)}.",
        )
    )

    a1_s, a4_s = rel_drop("A1", "weather_sweep_drop"), rel_drop("A4", "weather_sweep_drop")
    a1_b, a4_b = rel_drop("A1", "bdd_shift_drop"), rel_drop("A4", "bdd_shift_drop")
    checks = [
        _check(
            "Relative sweep drop, A1 minus A4 (positive means A4 drops less)",
            _diff(a1_s, a4_s),
            ">",
            0.0,
            unit="%",
        ),
        _check(
            "Relative BDD100K shift drop, A1 minus A4 (positive means A4 drops less)",
            _diff(a1_b, a4_b),
            ">",
            0.0,
            unit="%",
        ),
    ]
    detail = (
        f"Sweep relative drop A1 {_fmt(a1_s)}% vs A4 {_fmt(a4_s)}%; "
        f"Cityscapes-to-BDD100K relative drop A1 {_fmt(a1_b)}% vs A4 {_fmt(a4_b)}%."
    )
    gates.append(_gate("G5", "Robustness drop smaller for A4 than A1", checks, detail))

    evals = efficiency["onnx_evals"]
    pm = efficiency.get("parity_metrics")
    a4_cs, a4_bdd = clean("A4"), bdd("A4", "overall", "miou")
    fp16_cs = _eval_metric(evals["fp16_cityscapes"])
    if fp16_cs is None:
        fp16_cs = _parity_value(pm, "fp16_cityscapes")
    fp16_bdd = _eval_metric(evals["fp16_bdd100k"])
    if fp16_bdd is None:
        fp16_bdd = _parity_value(pm, "fp16_bdd100k")
    checks = [
        _check("FP16 minus PyTorch A4 clean Cityscapes mIoU", _diff(fp16_cs, a4_cs), "abs<=", 0.2),
        _check("FP16 minus PyTorch A4 BDD100K mIoU", _diff(fp16_bdd, a4_bdd), "abs<=", 0.2),
    ]
    gates.append(
        _gate(
            "G6",
            "ONNX FP16 parity within 0.2 mIoU of PyTorch A4",
            checks,
            f"Cityscapes {_fmt(checks[0]['value'], True)}, BDD100K {_fmt(checks[1]['value'], True)}.",
        )
    )

    int8_bdd = _eval_metric(evals["int8_bdd100k"])
    int8_road = _eval_metric(evals["int8_bdd100k"], "road_iou")
    int8_sweep = (
        _round(evals["int8_sweep"]["data"].get("mean_sweep_miou")) if evals["int8_sweep"] else None
    )
    if int8_bdd is None:
        int8_bdd = _parity_value(pm, "int8_bdd100k")
    if int8_road is None:
        int8_road = _parity_value(pm, "int8_bdd100k", "road_iou")
    if int8_sweep is None:
        int8_sweep = _parity_value(pm, "int8_sweep", "mean_sweep_miou")
    fp32_sweep = sweep("A4")
    if evals["fp32_sweep"]:
        fp32_sweep = _round(evals["fp32_sweep"]["data"].get("mean_sweep_miou")) or fp32_sweep
    checks = [
        _check(
            "INT8 minus FP32 A4 BDD100K road IoU",
            _diff(int8_road, bdd("A4", "overall", "road_iou")),
            "abs<=",
            1.0,
        ),
        _check("INT8 minus FP32 A4 BDD100K mIoU", _diff(int8_bdd, a4_bdd), "abs<=", 1.0),
        _check("INT8 minus FP32 A4 mean sweep mIoU", _diff(int8_sweep, fp32_sweep), "abs<=", 1.0),
    ]
    gates.append(
        _gate(
            "G7",
            "ONNX INT8 parity within 1.0 of FP32 A4",
            checks,
            f"BDD100K road {_fmt(checks[0]['value'], True)}, mIoU {_fmt(checks[1]['value'], True)}, "
            f"sweep {_fmt(checks[2]['value'], True)}.",
        )
    )

    lat = efficiency["latency"]

    def p50(key: str) -> float | None:
        return lat[key]["p50_ms"] if lat.get(key) else None

    pt_cpu, int8_cpu = p50("pytorch_cpu_fp32"), p50("onnx_cpu_int8")
    pt_gpu, fp16_gpu = p50("pytorch_gpu_fp32"), p50("onnx_gpu_fp16")
    checks = [
        _check(
            "CPU: PyTorch FP32 p50 minus INT8 ONNX Runtime p50 (must be > 0)",
            _diff(pt_cpu, int8_cpu),
            ">",
            0.0,
            unit="ms",
        ),
        _check(
            "GPU: FP16 ONNX Runtime p50 minus PyTorch FP32 p50 (must be <= 0)",
            _diff(fp16_gpu, pt_gpu),
            "<=",
            0.0,
            unit="ms",
        ),
    ]
    gates.append(
        _gate(
            "G8",
            "Export speed: INT8 CPU faster than PyTorch CPU; FP16 GPU no slower than PyTorch GPU",
            checks,
            f"CPU p50 PyTorch {_fmt(pt_cpu)} ms vs INT8 ORT {_fmt(int8_cpu)} ms; "
            f"GPU p50 PyTorch {_fmt(pt_gpu)} ms vs FP16 ORT {_fmt(fp16_gpu)} ms.",
        )
    )

    if readme_text is None:
        gates.append(
            _gate(
                "G9",
                "Honesty: README reports every model and failed gate",
                [],
                "README not found.",
                "pending",
            )
        )
    else:
        text = readme_text.lower()
        names = {
            "A1": ["a1"],
            "A2": ["a2"],
            "A3": ["a3"],
            "A4": ["a4"],
            "segformer_b5": ["segformer-b5", "segformer b5"],
            "mask2former_swin_l": ["mask2former"],
            "eomt_large": ["eomt"],
        }
        missing = [mid for mid, keys in names.items() if not any(k in text for k in keys)]
        failed = [g["id"] for g in gates if g["status"] == "fail"]
        unreported = [g for g in failed if g.lower() not in text]
        checks = [
            {
                "name": "README mentions all seven models",
                "value": 7 - len(missing),
                "op": "==",
                "threshold": 7,
                "unit": "models",
                "passed": not missing,
            },
            {
                "name": "README names every failed gate",
                "value": len(failed) - len(unreported),
                "op": "==",
                "threshold": len(failed),
                "unit": "gates",
                "passed": not unreported,
            },
        ]
        detail = (
            "README mentions all seven models."
            if not missing
            else f"Missing: {', '.join(missing)}."
        )
        if failed:
            detail += f" Failed gates: {', '.join(failed)}."
            if unreported:
                detail += f" Not named in README: {', '.join(unreported)}."
        gates.append(
            _gate("G9", "Honesty: README reports every model and failed gate", checks, detail)
        )

    num_scenes = manifest_scene_count(manifest)
    checks = [
        {
            "name": "Static viewer files present (index.html, app.js, styles.css)",
            "value": None if viewer_present is None else int(viewer_present),
            "op": "==",
            "threshold": 1,
            "unit": "",
            "passed": viewer_present,
        },
        {
            "name": "Sample manifest with rendered scenes present",
            "value": num_scenes,
            "op": ">",
            "threshold": 0,
            "unit": "scenes",
            "passed": True if num_scenes else None,
        },
    ]
    detail = (
        f"Viewer is static; {num_scenes} sample scenes in manifest."
        if num_scenes
        else "Viewer is static; sample scenes not rendered yet."
    )
    gates.append(
        _gate(
            "G10",
            "Viewer: static, no backend, slider, severity slider, GT toggle, table, gallery",
            checks,
            detail,
        )
    )
    return gates


def build_bundle(
    results_dir: Path,
    manifest_path: Path | None = None,
    readme_path: Path | None = None,
    viewer_dir: Path | None = None,
) -> dict[str, Any]:
    models, sources = collect_models(results_dir)
    efficiency, eff_sources = collect_efficiency(results_dir)
    manifest = _load(manifest_path) if manifest_path else None
    readme_text = (
        readme_path.read_text(encoding="utf-8") if readme_path and readme_path.is_file() else None
    )
    viewer_present = (
        None
        if viewer_dir is None
        else all((viewer_dir / f).is_file() for f in ("index.html", "app.js", "styles.css"))
    )
    gates = evaluate_gates(models, efficiency, manifest, readme_text, viewer_present)

    pending: list[str] = []
    for m in models:
        if m["clean_cityscapes"] is None:
            pending.append(f"{m['id']} clean Cityscapes val")
        if m["bdd100k"] is None:
            pending.append(f"{m['id']} BDD100K val")
        if m["weather_sweep"] is None or not m["weather_sweep"]["complete"]:
            pending.append(f"{m['id']} synthetic weather sweep")
    for key in ("pytorch_gpu_fp32", "pytorch_cpu_fp32", "onnx_gpu_fp16", "onnx_cpu_int8"):
        if efficiency["latency"][key] is None:
            pending.append(f"latency {key}")
    if manifest is None:
        pending.append("viewer sample manifest")

    sweep_sizes = sorted(
        {
            m["weather_sweep"]["num_images"]
            for m in models
            if m["weather_sweep"] and m["weather_sweep"]["num_images"]
        }
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": sorted(set(sources + eff_sources)),
        "pending": pending,
        "protocol": {
            "sweep_conditions": list(CONDITIONS),
            "sweep_severities": SEVERITY_LEVELS,
            "sweep_images_per_cell": sweep_sizes,
            "low_light_slice": "darkest 20% of BDD100K val by mean BT.601 luminance",
            "published_clean_miou": {
                k: {"miou": v[0], "source": v[1]} for k, v in PUBLISHED_CLEAN_MIOU.items()
            },
        },
        "models": models,
        "efficiency": efficiency,
        "gates": gates,
        "samples": {
            "manifest_present": manifest is not None,
            "num_scenes": manifest_scene_count(manifest),
        },
    }


def default_results_dir() -> Path:
    local = REPO_ROOT / "results"
    if local.is_dir():
        return local
    # Worktrees do not carry the untracked results/ directory; use the main checkout's copy.
    try:
        import subprocess

        common = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        main_root = (REPO_ROOT / common).resolve().parent
        if (main_root / "results").is_dir():
            return main_root / "results"
    except Exception:  # noqa: BLE001 - git may be unavailable
        pass
    return local


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "viewer" / "data" / "results.json"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "viewer" / "assets" / "samples" / "manifest.json",
    )
    parser.add_argument("--readme", type=Path, default=REPO_ROOT / "README.md")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = args.results_dir or default_results_dir()
    if not results_dir.is_dir():
        print(f"results directory not found: {results_dir}", file=sys.stderr)
        return 1
    bundle = build_bundle(results_dir, args.manifest, args.readme, REPO_ROOT / "viewer")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} from {results_dir}")
    for gate in bundle["gates"]:
        print(f"  {gate['id']:<4} {gate['status']:<8} {gate['detail']}")
    if bundle["pending"]:
        print("  pending: " + ", ".join(bundle["pending"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for scripts/build_results_bundle.py: schema, partial inputs, and gate evaluation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "build_results_bundle.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("build_results_bundle", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bundle_mod = _load_module()

MODEL_IDS = ["A1", "A2", "A3", "A4", "segformer_b5", "mask2former_swin_l", "eomt_large"]


def _metrics(miou: float, road: float, n: int) -> dict[str, Any]:
    return {"miou": miou, "road_iou": road, "road_sidewalk_iou": road + 1.0, "num_images": n}


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _clean(results: Path, rel: str, model: str, miou: float, params: int) -> None:
    _write(
        results / rel,
        {
            "model": model,
            "dataset": "cityscapes",
            "param_count": params,
            "metrics": _metrics(miou, 98.0, 500),
        },
    )


def _bdd(results: Path, name: str, overall: tuple[float, float], low: tuple[float, float]) -> None:
    _write(
        results / "day2" / "bdd100k" / f"{name}_bdd100k_val.json",
        {
            "dataset": "bdd100k",
            "param_count": 3_719_027,
            "metrics": {
                "overall": _metrics(*overall, 1000),
                "low_light": _metrics(*low, 200),
                "daytime": _metrics(overall[0] + 2, overall[1] + 1, 800),
            },
        },
    )


def _sweep(
    results: Path, name: str, value: float, conditions: tuple[str, ...] | None = None
) -> None:
    conds = conditions or bundle_mod.CONDITIONS
    sweep = {c: {s: _metrics(value, value + 5, 100) for s in bundle_mod.SEVERITIES} for c in conds}
    _write(
        results / "day2" / "weather_sweep" / f"{name}_cityscapes_sweep_n100.json",
        {
            "dataset": "cityscapes_sweep",
            "num_evaluated": 100,
            "num_total": 500,
            "mean_sweep_miou": value,
            "sweep": sweep,
        },
    )


@pytest.fixture
def results(tmp_path: Path) -> Path:
    root = tmp_path / "results"
    _clean(root, "day1/segformer_b0_cityscapes_clean.json", "segformer_b0", 76.19, 3_719_027)
    _clean(root, "day1/segformer_b5_cityscapes_clean.json", "segformer_b5", 82.22, 84_607_955)
    _clean(
        root,
        "day1/mask2former_swin_l_cityscapes_clean.json",
        "mask2former_swin_l",
        83.10,
        215_455_112,
    )
    _clean(root, "day1/eomt_large_cityscapes_clean.json", "eomt_large", 84.16, 319_032_340)
    _clean(root, "day2/A2_cityscapes_clean.json", "segformer_b0", 76.31, 3_719_027)
    _clean(root, "day2/A3_cityscapes_clean.json", "segformer_b0", 75.35, 3_719_027)
    _clean(root, "day2/A4_cityscapes_clean.json", "segformer_b0", 75.32, 3_719_027)
    _bdd(root, "A1", (43.04, 85.87), (33.44, 81.91))
    _bdd(root, "A2", (42.80, 86.77), (32.88, 82.37))
    _bdd(root, "A3", (46.45, 87.65), (37.63, 86.89))
    _bdd(root, "A4", (46.73, 88.12), (38.42, 87.59))
    _bdd(root, "segformer_b5", (54.18, 92.46), (44.95, 91.21))
    _bdd(root, "mask2former_swin_l", (57.83, 93.77), (49.05, 93.38))
    _bdd(root, "eomt_large", (65.79, 95.55), (58.50, 95.39))
    _sweep(root, "A1", 49.13)
    return root


def _gates(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {g["id"]: g for g in bundle["gates"]}


def test_schema_lists_all_seven_models(results: Path) -> None:
    bundle = bundle_mod.build_bundle(results)
    assert bundle["schema_version"] == 1
    assert [m["id"] for m in bundle["models"]] == MODEL_IDS
    for model in bundle["models"]:
        assert set(model) >= {
            "id",
            "label",
            "family",
            "params",
            "clean_cityscapes",
            "bdd100k",
            "weather_sweep",
            "bdd_shift_drop",
        }
        assert model["params"] > 0
        assert set(model["bdd100k"]) >= {"overall", "low_light", "daytime"}
    assert [g["id"] for g in bundle["gates"]] == [f"G{i}" for i in range(11)]
    json.dumps(bundle)  # must be serialisable


def test_missing_results_are_null_not_invented(results: Path) -> None:
    bundle = bundle_mod.build_bundle(results)
    by_id = {m["id"]: m for m in bundle["models"]}
    assert by_id["A1"]["weather_sweep"]["mean_miou"] == pytest.approx(49.13)
    for mid in MODEL_IDS[1:]:
        assert by_id[mid]["weather_sweep"] is None
        assert by_id[mid]["weather_sweep_drop"] is None
    assert all(v is None for v in bundle["efficiency"]["latency"].values())
    assert "A4 synthetic weather sweep" in bundle["pending"]
    gates = _gates(bundle)
    assert gates["G3"]["status"] == "pending"
    assert gates["G6"]["status"] == "pending"
    assert gates["G8"]["status"] == "pending"


def test_empty_results_dir_produces_nulls(tmp_path: Path) -> None:
    bundle = bundle_mod.build_bundle(tmp_path)
    assert all(m["clean_cityscapes"] is None and m["bdd100k"] is None for m in bundle["models"])
    assert all(g["status"] in {"pending", "manual"} for g in bundle["gates"] if g["id"] != "G9")


def test_g2_fails_on_road_iou_gain_below_target(results: Path) -> None:
    g2 = _gates(bundle_mod.build_bundle(results))["G2"]
    # Road IoU gain is 88.12 - 85.87 = 2.25, below the 3.0 target, so G2 fails even
    # though the sweep comparison is still pending.
    assert g2["status"] == "fail"
    checks = {c["name"]: c for c in g2["checks"]}
    road = checks["BDD100K overall road IoU gain (A4 - A1)"]
    assert road["value"] == pytest.approx(2.25, abs=1e-6)
    assert road["passed"] is False
    assert checks["BDD100K overall mIoU gain (A4 - A1)"]["passed"] is True
    low_light = checks["BDD100K low-light road IoU change (A4 - A1)"]
    assert low_light["value"] == pytest.approx(5.68, abs=1e-6)
    assert low_light["passed"] is True
    assert checks["Mean synthetic sweep mIoU gain (A4 - A1)"]["passed"] is None


def test_complete_sweep_settles_sweep_gates(results: Path) -> None:
    _sweep(results, "A2", 45.0)
    _sweep(results, "A3", 58.0)
    _sweep(results, "A4", 60.0)
    bundle = bundle_mod.build_bundle(results)
    gates = _gates(bundle)
    assert gates["G2"]["status"] == "fail"  # road IoU gain still short of 3.0
    assert gates["G3"]["status"] == "pass"
    assert gates["G5"]["status"] == "pass"
    a4 = next(m for m in bundle["models"] if m["id"] == "A4")
    assert a4["weather_sweep"]["complete"] is True
    assert a4["weather_sweep"]["conditions"]["fog"]["mean_miou"] == pytest.approx(60.0)
    drop = a4["weather_sweep_drop"]
    assert drop["absolute_drop"] == pytest.approx(75.32 - 60.0)


def test_partial_sweep_is_not_treated_as_complete(results: Path) -> None:
    _sweep(results, "A4", 60.0, conditions=("fog", "night"))
    bundle = bundle_mod.build_bundle(results)
    a4 = next(m for m in bundle["models"] if m["id"] == "A4")
    assert a4["weather_sweep"]["complete"] is False
    assert a4["weather_sweep"]["mean_miou"] is None
    assert _gates(bundle)["G3"]["status"] == "pending"


def test_g4_clean_regression_cap(results: Path) -> None:
    assert _gates(bundle_mod.build_bundle(results))["G4"]["status"] == "pass"
    _clean(results, "day2/A4_cityscapes_clean.json", "segformer_b0", 74.0, 3_719_027)
    assert _gates(bundle_mod.build_bundle(results))["G4"]["status"] == "fail"


def test_g0_flags_large_gap_to_published_score(results: Path) -> None:
    assert _gates(bundle_mod.build_bundle(results))["G0"]["status"] == "pass"
    _clean(results, "day1/segformer_b0_cityscapes_clean.json", "segformer_b0", 70.0, 3_719_027)
    assert _gates(bundle_mod.build_bundle(results))["G0"]["status"] == "fail"


def test_latency_and_export_gates(results: Path) -> None:
    bench = results / "day3" / "bench"
    base = {"warmup_runs": 50, "timed_runs": 200, "hardware": {"device": "cpu"}}
    _write(
        bench / "b0_pt_cpu_fp32.json",
        {**base, "runtime": "pytorch", "p50_ms": 900.0, "p95_ms": 950.0, "fps": 1.1},
    )
    _write(
        bench / "b0_ort_cpu_int8.json",
        {
            **base,
            "runtime": "onnxruntime",
            "p50_ms": 400.0,
            "p95_ms": 420.0,
            "fps": 2.5,
            "model_size_mb": 4.1,
        },
    )
    _write(
        bench / "b0_pt_cuda_fp32.json",
        {**base, "runtime": "pytorch", "p50_ms": 20.0, "p95_ms": 21.0, "fps": 50.0},
    )
    _write(
        bench / "b0_ort_cuda_fp16.json",
        {
            **base,
            "runtime": "onnxruntime",
            "p50_ms": 12.0,
            "p95_ms": 12.5,
            "fps": 83.3,
            "model_size_mb": 7.5,
        },
    )
    bundle = bundle_mod.build_bundle(results)
    assert _gates(bundle)["G8"]["status"] == "pass"
    assert bundle["efficiency"]["sizes_mb"]["int8_mb"] == pytest.approx(4.1)
    assert bundle["efficiency"]["sizes_mb"]["fp16_mb"] == pytest.approx(7.5)

    _write(bench / "b0_ort_cpu_int8.json", {**base, "p50_ms": 950.0, "p95_ms": 960.0, "fps": 1.0})
    assert _gates(bundle_mod.build_bundle(results))["G8"]["status"] == "fail"


def test_onnx_parity_gates_read_exported_model_evals(results: Path) -> None:
    day3 = results / "day3" / "eval"
    _write(day3 / "fp16_cityscapes_clean.json", {"metrics": _metrics(75.30, 98.0, 500)})
    _write(day3 / "fp16_bdd100k_val.json", {"metrics": {"overall": _metrics(46.70, 88.1, 1000)}})
    _write(day3 / "int8_bdd100k_val.json", {"metrics": {"overall": _metrics(46.20, 87.6, 1000)}})
    _write(day3 / "int8_cityscapes_sweep_n100.json", {"mean_sweep_miou": 59.5})
    _sweep(results, "A4", 60.0)
    gates = _gates(bundle_mod.build_bundle(results))
    assert gates["G6"]["status"] == "pass"
    assert gates["G7"]["status"] == "pass"

    _write(day3 / "fp16_cityscapes_clean.json", {"metrics": _metrics(74.9, 98.0, 500)})
    assert _gates(bundle_mod.build_bundle(results))["G6"]["status"] == "fail"


def test_manifest_controls_g10(results: Path, tmp_path: Path) -> None:
    viewer = tmp_path / "viewer"
    viewer.mkdir()
    for name in ("index.html", "app.js", "styles.css"):
        (viewer / name).write_text("", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    _write(manifest, {"scenes": []})
    assert (
        _gates(bundle_mod.build_bundle(results, manifest, None, viewer))["G10"]["status"]
        == "pending"
    )
    _write(manifest, {"scenes": [{"id": "s1"}]})
    bundle = bundle_mod.build_bundle(results, manifest, None, viewer)
    assert _gates(bundle)["G10"]["status"] == "pass"
    assert bundle["samples"] == {"manifest_present": True, "num_scenes": 1}


def test_cli_writes_bundle(results: Path, tmp_path: Path) -> None:
    out = tmp_path / "out" / "results.json"
    rc = bundle_mod.main(
        [
            "--results-dir",
            str(results),
            "--output",
            str(out),
            "--manifest",
            str(tmp_path / "missing.json"),
        ]
    )
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["models"]) == 7


def test_committed_viewer_files_exist() -> None:
    viewer = REPO_ROOT / "viewer"
    for rel in ("index.html", "app.js", "styles.css", "data/results.json"):
        assert (viewer / rel).is_file(), rel
    html = (viewer / "index.html").read_text(encoding="utf-8")
    assert '<script src="app.js"></script>' in html
    for control in (
        "compare-stage",
        "severity-slider",
        "condition-picker",
        "view-mode",
        "results-table",
        "gallery-grid",
        "gates-table",
    ):
        assert f'id="{control}"' in html, control
    data = json.loads((viewer / "data" / "results.json").read_text(encoding="utf-8"))
    assert [m["id"] for m in data["models"]] == MODEL_IDS


def test_real_results_if_available() -> None:
    results = bundle_mod.default_results_dir()
    if not (results / "day2" / "bdd100k").is_dir():
        pytest.skip("local results directory not available")
    bundle = bundle_mod.build_bundle(results)
    g2 = _gates(bundle)["G2"]
    assert g2["status"] in {"pass", "fail", "pending"}


def test_nested_bench_files_and_rendered_manifest(results: Path, tmp_path: Path) -> None:
    bench = results / "day3" / "bench"
    hw_gpu = {"gpu_name": "NVIDIA A40", "device": "cuda", "num_threads": 48}
    hw_cpu = {"cpu_model": "Intel(R) Xeon(R) Processor", "device": "cpu", "num_threads": 4}

    def nested(p50: float, hw: dict[str, Any], size: float | None = None) -> dict[str, Any]:
        window = {"p50_ms": p50, "p95_ms": p50 + 1, "fps": 1000 / p50, "hardware": hw}
        if size is not None:
            window["model_size_mb"] = size
        return {"window": window, "full_frame": {**window, "p50_ms": p50 * 3}}

    _write(bench / "b0_pt_cuda_fp32.json", nested(27.0, hw_gpu))
    _write(bench / "b0_ort_cuda_fp16.json", nested(18.0, hw_gpu, 7.3))
    _write(bench / "b0_pt_cpu_fp32.json", nested(1400.0, hw_cpu))
    _write(bench / "b0_ort_cpu_int8.json", nested(320.0, hw_cpu, 7.5))
    bundle = bundle_mod.build_bundle(results)
    lat = bundle["efficiency"]["latency"]
    assert lat["pytorch_gpu_fp32"]["p50_ms"] == pytest.approx(27.0)
    assert lat["onnx_cpu_int8"]["full_frame"]["p50_ms"] == pytest.approx(960.0)
    assert lat["pytorch_gpu_fp32"]["device"] == "NVIDIA A40"
    assert lat["pytorch_cpu_fp32"]["device"].startswith("CPU (")
    assert _gates(bundle)["G8"]["status"] == "pass"

    manifest = tmp_path / "manifest.json"
    _write(manifest, {"sweep": {"scenes": [27, 110, 455]}, "bdd100k": {"samples": [{}, {}]}})
    assert bundle_mod.manifest_scene_count(json.loads(manifest.read_text())) == 5
    viewer = tmp_path / "viewer"
    viewer.mkdir()
    for name in ("index.html", "app.js", "styles.css"):
        (viewer / name).write_text("", encoding="utf-8")
    assert (
        _gates(bundle_mod.build_bundle(results, manifest, None, viewer))["G10"]["status"] == "pass"
    )

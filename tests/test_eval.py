"""Unit tests for sliding-window stitching, metrics, robustness drop, and Gate G2-G5 checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from weather_seg.data import IGNORE_INDEX, NUM_CLASSES
from weather_seg.eval import (
    ConfusionMatrixMetrics,
    compute_robustness_drop,
    compute_window_starts,
    evaluate_gates,
    sliding_window_inference,
    write_results_json,
)


def test_window_starts_cover_exact_extent() -> None:
    assert compute_window_starts(2048, 1024, 768) == [0, 768, 1024]
    assert compute_window_starts(1024, 1024, 768) == [0]
    assert compute_window_starts(720, 1024, 768) == [0]


@pytest.mark.parametrize(
    ("shape", "policy"),
    [
        ((64, 128, 3), "pad"),  # landscape wide (like Cityscapes 1024x2048 scaled)
        ((48, 80, 3), "pad"),  # landscape small height (like BDD100K 720x1280)
        ((80, 48, 3), "pad"),  # portrait frame (like BDD100K 1280x720)
        ((48, 80, 3), "resize_short_side"),  # resize short side landscape
        ((80, 48, 3), "resize_short_side"),  # resize short side portrait
    ],
)
def test_sliding_window_handles_arbitrary_and_portrait_shapes(
    shape: tuple[int, int, int], policy: str
) -> None:
    img = np.full(shape, 100, dtype=np.uint8)

    def constant_predictor(crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        out = np.zeros((NUM_CLASSES, h, w), dtype=np.float32)
        out[0] = 2.0  # road logit
        out[1] = 1.0  # sidewalk logit
        return out

    logits = sliding_window_inference(
        img,
        constant_predictor,
        window_size=64,
        stride=48,
        num_classes=NUM_CLASSES,
        small_frame_policy=policy,  # type: ignore[arg-type]
    )
    assert logits.shape == (NUM_CLASSES, shape[0], shape[1])
    assert np.allclose(logits[0], 2.0, atol=1e-4)
    assert np.allclose(logits[1], 1.0, atol=1e-4)


def test_confusion_matrix_metrics_road_and_merged_drivable_iou(tmp_path: Path) -> None:
    metrics = ConfusionMatrixMetrics()
    # 4 pixels: road(0), sidewalk(1), building(2), ignore(255)
    target = np.array([[0, 1], [2, IGNORE_INDEX]], dtype=np.uint8)
    # Predict road(0) as sidewalk(1), sidewalk(1) as road(0), building(2) exact, ignore ignored.
    pred = np.array([[1, 0], [2, 5]], dtype=np.uint8)
    metrics.update(pred, target)
    res = metrics.compute()

    assert res["num_images"] == 1
    assert res["road_iou"] == pytest.approx(0.0)
    # Merged road+sidewalk treats {0,1} as one positive class -> 2/2 = 100% IoU!
    assert res["road_sidewalk_iou"] == pytest.approx(100.0)
    assert res["per_class_iou"]["building"] == pytest.approx(100.0)
    assert res["miou"] == pytest.approx(100.0 / 3.0, abs=1e-3)

    out_json = write_results_json(tmp_path / "res.json", res)
    assert out_json.is_file()


def test_robustness_drop_and_gate_evaluation() -> None:
    drop = compute_robustness_drop(clean_score=76.0, adverse_score=57.0)
    assert drop["absolute_drop"] == pytest.approx(19.0)
    assert drop["relative_drop_pct"] == pytest.approx(25.0)

    gates = evaluate_gates(
        {
            "A1": {
                "clean_miou": 76.0,
                "sweep_miou": 42.0,
                "bdd_miou": 40.0,
                "bdd_road_iou": 78.0,
                "bdd_low_light_miou": 32.0,
                "bdd_low_light_road_iou": 70.0,
            },
            "A2": {"sweep_miou": 43.0},
            "A3": {"sweep_miou": 51.0},
            "A4": {
                "clean_miou": 75.2,
                "sweep_miou": 55.0,
                "bdd_miou": 45.0,
                "bdd_road_iou": 83.5,
                "bdd_low_light_miou": 36.0,
                "bdd_low_light_road_iou": 75.0,
            },
        }
    )
    assert gates["G2"]["passed"] is True
    assert gates["G3"]["passed"] is True
    assert gates["G4"]["passed"] is True
    assert gates["G5"]["passed"] is True

"""Fast confusion-matrix segmentation metrics, robustness drop, and Gate G0-G8 checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from weather_seg.data.cityscapes import (
    CITYSCAPES_CLASSES,
    IGNORE_INDEX,
    NUM_CLASSES,
    ROAD_CLASS_ID,
    SIDEWALK_CLASS_ID,
)


class ConfusionMatrixMetrics:
    """Streaming 19-class confusion matrix for Cityscapes/BDD100K semantic segmentation."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        ignore_index: int = IGNORE_INDEX,
        class_names: tuple[str, ...] = CITYSCAPES_CLASSES,
    ) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.num_images = 0

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        """Accumulate a single predicted trainId map and ground-truth trainId map."""
        pred_arr = np.asarray(pred, dtype=np.int64)
        target_arr = np.asarray(target, dtype=np.int64)
        if pred_arr.shape != target_arr.shape:
            raise ValueError(f"pred shape {pred_arr.shape} != target shape {target_arr.shape}")

        valid = (
            (target_arr != self.ignore_index)
            & (target_arr >= 0)
            & (target_arr < self.num_classes)
            & (pred_arr >= 0)
            & (pred_arr < self.num_classes)
        )
        t_valid = target_arr[valid]
        p_valid = pred_arr[valid]
        bins = t_valid * self.num_classes + p_valid
        counts = np.bincount(bins, minlength=self.num_classes * self.num_classes)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)
        self.num_images += 1

    def compute(self) -> dict[str, Any]:
        """Compute mIoU, primary road IoU, merged road+sidewalk IoU, and per-class IoU (%)."""
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        denom = tp + fp + fn

        per_class = np.where(denom > 0, (tp / np.maximum(denom, 1.0)) * 100.0, np.nan)
        valid_classes = ~np.isnan(per_class)
        miou = float(np.mean(per_class[valid_classes])) if np.any(valid_classes) else 0.0

        road_iou = (
            float(per_class[ROAD_CLASS_ID]) if not np.isnan(per_class[ROAD_CLASS_ID]) else 0.0
        )

        drivable_ids = [ROAD_CLASS_ID, SIDEWALK_CLASS_ID]
        merged_tp = float(cm[np.ix_(drivable_ids, drivable_ids)].sum())
        merged_target = float(cm[drivable_ids, :].sum())
        merged_pred = float(cm[:, drivable_ids].sum())
        merged_denom = merged_target + merged_pred - merged_tp
        road_sidewalk_iou = (merged_tp / merged_denom * 100.0) if merged_denom > 0 else 0.0

        per_class_dict = {
            name: (None if np.isnan(per_class[idx]) else round(float(per_class[idx]), 4))
            for idx, name in enumerate(self.class_names[: self.num_classes])
        }

        return {
            "num_images": self.num_images,
            "miou": round(miou, 4),
            "road_iou": round(road_iou, 4),
            "road_sidewalk_iou": round(float(road_sidewalk_iou), 4),
            "per_class_iou": per_class_dict,
        }


def compute_robustness_drop(clean_score: float, adverse_score: float) -> dict[str, float]:
    """Compute absolute (points) and relative (%) robustness drop from clean to adverse."""
    abs_drop = float(clean_score - adverse_score)
    rel_drop_pct = (abs_drop / clean_score * 100.0) if clean_score > 0 else 0.0
    return {
        "clean_score": round(float(clean_score), 4),
        "adverse_score": round(float(adverse_score), 4),
        "absolute_drop": round(abs_drop, 4),
        "relative_drop_pct": round(float(rel_drop_pct), 4),
    }


def evaluate_gates(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Evaluate frozen protocol gates G2-G5 from an ablation summary dictionary."""
    results: dict[str, dict[str, Any]] = {}
    a1 = summary.get("A1", {})
    a2 = summary.get("A2", {})
    a3 = summary.get("A3", {})
    a4 = summary.get("A4", {})

    if a1 and a4:
        bdd_road_gain = a4["bdd_road_iou"] - a1["bdd_road_iou"]
        bdd_miou_gain = a4["bdd_miou"] - a1["bdd_miou"]
        low_light_ok = (
            a4["bdd_low_light_road_iou"] >= a1["bdd_low_light_road_iou"]
            and a4["bdd_low_light_miou"] >= a1["bdd_low_light_miou"]
        )
        sweep_gain = a4["sweep_miou"] - a1["sweep_miou"]
        results["G2"] = {
            "passed": (
                bdd_road_gain >= 3.0 and bdd_miou_gain >= 2.0 and low_light_ok and sweep_gain >= 5.0
            ),
            "bdd_road_gain": round(bdd_road_gain, 4),
            "bdd_miou_gain": round(bdd_miou_gain, 4),
            "low_light_non_regression": low_light_ok,
            "sweep_miou_gain": round(sweep_gain, 4),
        }

        clean_diff = a4["clean_miou"] - a1["clean_miou"]
        results["G4"] = {
            "passed": clean_diff >= -1.5,
            "clean_miou_diff": round(clean_diff, 4),
        }

        a1_sweep_drop = compute_robustness_drop(a1["clean_miou"], a1["sweep_miou"])
        a4_sweep_drop = compute_robustness_drop(a4["clean_miou"], a4["sweep_miou"])
        a1_bdd_drop = compute_robustness_drop(a1["clean_miou"], a1["bdd_miou"])
        a4_bdd_drop = compute_robustness_drop(a4["clean_miou"], a4["bdd_miou"])
        results["G5"] = {
            "passed": (
                a4_sweep_drop["relative_drop_pct"] < a1_sweep_drop["relative_drop_pct"]
                and a4_bdd_drop["relative_drop_pct"] < a1_bdd_drop["relative_drop_pct"]
            ),
            "a1_sweep_rel_drop_pct": a1_sweep_drop["relative_drop_pct"],
            "a4_sweep_rel_drop_pct": a4_sweep_drop["relative_drop_pct"],
            "a1_bdd_rel_drop_pct": a1_bdd_drop["relative_drop_pct"],
            "a4_bdd_rel_drop_pct": a4_bdd_drop["relative_drop_pct"],
        }

    if a2 and a3 and a4:
        results["G3"] = {
            "passed": (
                (a3["sweep_miou"] > a2["sweep_miou"]) and (a4["sweep_miou"] > a2["sweep_miou"])
            ),
            "a3_minus_a2_sweep_miou": round(a3["sweep_miou"] - a2["sweep_miou"], 4),
            "a4_minus_a2_sweep_miou": round(a4["sweep_miou"] - a2["sweep_miou"], 4),
        }

    return results


def write_results_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write an evaluation or benchmark report to JSON with stable formatting."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path

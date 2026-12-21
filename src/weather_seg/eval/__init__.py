"""Sliding-window inference and segmentation evaluation metrics."""

from weather_seg.eval.metrics import (
    ConfusionMatrixMetrics,
    compute_robustness_drop,
    evaluate_gates,
    write_results_json,
)
from weather_seg.eval.sliding_window import (
    compute_window_starts,
    sliding_window_inference,
)

__all__ = [
    "ConfusionMatrixMetrics",
    "compute_robustness_drop",
    "compute_window_starts",
    "evaluate_gates",
    "sliding_window_inference",
    "write_results_json",
]

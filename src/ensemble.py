"""Ensemble of two models: weighted average of their tag probabilities.

The weight and the decision threshold are both tuned on the validation set,
so the test set stays untouched until the final evaluation.
"""
from __future__ import annotations

import numpy as np

from src.metrics import best_threshold, evaluate


def tune_ensemble(y_val: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray,
                  weights=np.linspace(0, 1, 11)) -> tuple[float, float]:
    """Return (weight of model A, threshold) maximizing micro F1 on validation."""
    best = None
    for w in weights:
        scores = w * scores_a + (1 - w) * scores_b
        t = best_threshold(y_val, scores)
        f1 = evaluate(y_val, scores, t)["f1_micro"]
        if best is None or f1 > best[0]:
            best = (f1, float(w), t)
    return best[1], best[2]


def combine(scores_a: np.ndarray, scores_b: np.ndarray, weight: float) -> np.ndarray:
    return weight * scores_a + (1 - weight) * scores_b

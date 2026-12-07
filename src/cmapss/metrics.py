"""Error measures for RUL prediction.

All functions take the true RUL and the predicted RUL (cycles) as array-likes.
"""
from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    """Root mean squared error: typical error size, big mistakes weigh extra."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sqrt(np.mean(d**2)))


def mae(y_true, y_pred) -> float:
    """Mean absolute error: the average miss, in cycles."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.mean(np.abs(d)))


def nasa_score(y_true, y_pred) -> float:
    """Asymmetric PHM08 score (lower is better).

    d = predicted - true. Predicting too LATE (d > 0) is punished harder than
    predicting too EARLY (d < 0), because a late warning risks a failure.
    Note: the score is a SUM, so it grows with the number of samples.
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))
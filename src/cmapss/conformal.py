"""Split-conformal helper for one-sided RUL lower bounds."""
from __future__ import annotations

import numpy as np


def conformal_quantile(scores, alpha: float) -> float:
    """Return the value q that at least (1 - alpha) of future scores should not exceed.

    Uses the finite-sample rule: the k-th smallest score, k = ceil((n + 1) * (1 - alpha)).
    If there are too few scores for that level, returns infinity (no honest bound).
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if n == 0 or k > n:
        return float("inf")
    return float(s[k - 1])



def stage_index(pred, edges) -> np.ndarray:
    """Which life stage each PREDICTED RUL falls in (0 = closest to failure).

    edges like [0, 25, 50, 100, 126] define stages [0,25), [25,50), [50,100), [100,126).
    The stage uses the prediction because the true RUL is unknown in real operation.
    """
    pred = np.asarray(pred, dtype=float)
    return np.clip(np.digitize(pred, edges[1:-1]), 0, len(edges) - 2)


def stage_quantiles(pred, scores, edges, alpha: float) -> np.ndarray:
    """One safety margin per predicted-RUL stage (inf where a stage has too few scores)."""
    idx = stage_index(pred, edges)
    scores = np.asarray(scores, dtype=float)
    return np.array(
        [conformal_quantile(scores[idx == k], alpha) for k in range(len(edges) - 1)]
    )


def margin_for(pred, quantiles, edges) -> np.ndarray:
    """Look up the margin that belongs to each prediction's stage."""
    return np.asarray(quantiles)[stage_index(pred, edges)]
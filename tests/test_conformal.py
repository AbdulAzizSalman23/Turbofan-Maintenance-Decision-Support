import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cmapss.conformal import conformal_quantile  # noqa: E402


def test_known_value():
    # n = 9, alpha = 0.2 -> k = ceil(10 * 0.8) = 8 -> the 8th smallest score
    assert conformal_quantile([1, 2, 3, 4, 5, 6, 7, 8, 9], 0.2) == 8


def test_too_few_scores_gives_infinity():
    assert conformal_quantile([1, 2, 3], 0.1) == float("inf")


def test_coverage_is_about_right_on_exchangeable_data():
    rng = np.random.default_rng(0)
    cal = rng.normal(size=5000)
    new = rng.normal(size=100000)
    q = conformal_quantile(cal, 0.1)
    assert abs((new <= q).mean() - 0.9) < 0.01



def test_stage_index_boundaries():
    from cmapss.conformal import stage_index

    edges = [0, 25, 50, 100, 126]
    assert stage_index([0, 24.9, 25, 99, 125], edges).tolist() == [0, 0, 1, 2, 3]


def test_stage_margins_follow_each_stage():
    from cmapss.conformal import margin_for, stage_quantiles

    edges = [0, 50, 100]
    pred = np.array([10.0] * 20 + [80.0] * 20)
    scores = np.array([1.0] * 20 + [9.0] * 20)  # stage 1 errors are 9x bigger
    qs = stage_quantiles(pred, scores, edges, alpha=0.1)
    assert qs.tolist() == [1.0, 9.0]
    assert margin_for([5.0, 70.0], qs, edges).tolist() == [1.0, 9.0]
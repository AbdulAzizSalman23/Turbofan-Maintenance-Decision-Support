import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cmapss.metrics import mae, nasa_score, rmse  # noqa: E402


def test_perfect_prediction_gives_zero():
    y = [10, 20, 30]
    assert rmse(y, y) == 0 and mae(y, y) == 0 and nasa_score(y, y) == 0


def test_rmse_and_mae_known_values():
    assert mae([0, 0], [3, -3]) == 3
    assert rmse([0, 0], [3, -3]) == 3
    assert rmse([0, 0], [0, 4]) == pytest.approx(2 * 2**0.5)


def test_nasa_score_punishes_late_more_than_early():
    late = nasa_score([50], [60])    # predicted 10 cycles too late
    early = nasa_score([50], [40])   # predicted 10 cycles too early
    assert late > early > 0
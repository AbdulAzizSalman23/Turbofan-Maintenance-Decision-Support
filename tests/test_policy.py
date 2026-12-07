import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cmapss.policy import (  # noqa: E402
    best_threshold,
    evaluate_triggers,
    fixed_interval_triggers,
    oracle_triggers,
    predictive_triggers,
    run_to_failure_triggers,
)


def test_planned_replacement_counts_wasted_life():
    r = evaluate_triggers([100], [80], planned_cost=1, failure_cost=5)
    assert r["failures"] == 0
    assert r["mean_wasted_cycles"] == 20
    assert r["cost_per_1000_cycles"] == pytest.approx(1000 * 1 / 80)


def test_trigger_at_or_after_lifetime_is_a_failure():
    for trigger in (100, 150, np.inf):
        r = evaluate_triggers([100], [trigger], planned_cost=1, failure_cost=5)
        assert r["failures"] == 1
        assert r["cost_per_1000_cycles"] == pytest.approx(1000 * 5 / 100)


def test_fixed_interval_mixed_outcomes():
    lives = [100, 200]
    r = evaluate_triggers(lives, fixed_interval_triggers(lives, 150), 1, 5)
    assert r["failures"] == 1  # engine 1 fails at 100, engine 2 is replaced at 150
    assert r["cost_per_1000_cycles"] == pytest.approx(1000 * (5 + 1) / (100 + 150))


def test_predictive_trigger_and_persistence():
    preds = [np.array([50, 40, 30, 20, 10.0])]
    assert predictive_triggers(preds, 25, persist=1).tolist() == [4]
    assert predictive_triggers(preds, 25, persist=2).tolist() == [5]
    assert predictive_triggers(preds, 5, persist=1).tolist() == [np.inf]


def test_oracle_beats_run_to_failure():
    lives = [120, 200, 300]
    oracle = evaluate_triggers(lives, oracle_triggers(lives), 1, 5)
    rtf = evaluate_triggers(lives, run_to_failure_triggers(lives), 1, 5)
    assert oracle["failures"] == 0
    assert oracle["cost_per_1000_cycles"] < rtf["cost_per_1000_cycles"]


def test_holding_cost_is_paid_per_operated_cycle():
    r = evaluate_triggers([100], [80], planned_cost=1, failure_cost=5, holding_cost_per_cycle=0.01)
    assert r["cost_per_1000_cycles"] == pytest.approx(1000 * (1 + 0.01 * 80) / 80)


def test_lead_time_delays_replacement_and_can_cause_failure():
    preds = [np.array([30, 20, 10, 5, 3, 2, 1, 0.0])]  # engine lives 8 cycles
    # trigger at cycle 3 (pred 10 <= 10); a 6-cycle lead time means replacement at cycle 9 > 8 -> failure
    _, r = best_threshold(preds, [8], [10], 1, 1, 5, lead_time=6)
    assert r["failures"] == 1
    _, r = best_threshold(preds, [8], [10], 1, 1, 5, lead_time=2)
    assert r["failures"] == 0
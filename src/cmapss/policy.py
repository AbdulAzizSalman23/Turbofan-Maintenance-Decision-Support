"""Maintenance policies and their simulated cost.

All costs are HYPOTHETICAL modelling assumptions (cost units), not real prices.
Conventions: cycles are numbered from 1. A maintenance trigger at cycle t means the
engine is replaced at the end of cycle t. If t >= lifetime the engine failed first.
"""
from __future__ import annotations

import numpy as np


def evaluate_triggers(
    lifetimes,
    triggers,
    planned_cost: float,
    failure_cost: float,
    holding_cost_per_cycle: float = 0.0,
) -> dict:
    """Cost of one policy over a fleet of engines. Use np.inf for 'never triggered'.

    holding_cost_per_cycle: cost of keeping a spare part in stock, paid for every
    operated cycle (0 if no spare is held).
    """
    life = np.asarray(lifetimes, dtype=float)
    trig = np.asarray(triggers, dtype=float)
    failed = trig >= life
    operated = np.minimum(trig, life)
    cost = np.where(failed, failure_cost, planned_cost) + holding_cost_per_cycle * operated
    wasted = np.where(failed, 0.0, life - trig)  # useful cycles thrown away
    return {
        "cost_per_1000_cycles": float(1000 * cost.sum() / operated.sum()),
        "failures": int(failed.sum()),
        "mean_wasted_cycles": float(wasted.mean()),
    }


def run_to_failure_triggers(lifetimes) -> np.ndarray:
    return np.full(len(lifetimes), np.inf)


def fixed_interval_triggers(lifetimes, interval: float) -> np.ndarray:
    return np.full(len(lifetimes), float(interval))


def oracle_triggers(lifetimes) -> np.ndarray:
    """Perfect knowledge: replace one cycle before failure (not achievable in practice)."""
    return np.asarray(lifetimes, dtype=float) - 1


def predictive_triggers(pred_per_engine, threshold: float, persist: int = 3) -> np.ndarray:
    """First cycle where the predicted RUL has been <= threshold for `persist` cycles in a row."""
    out = []
    for preds in pred_per_engine:
        trigger, run = np.inf, 0
        for i, p in enumerate(preds):
            run = run + 1 if p <= threshold else 0
            if run >= persist:
                trigger = i + 1  # cycle numbers start at 1
                break
        out.append(trigger)
    return np.array(out, dtype=float)


def best_fixed_interval(lifetimes, intervals, planned_cost, failure_cost):
    """Interval with the lowest cost per cycle. Returns (interval, result_dict)."""
    scored = [
        (evaluate_triggers(lifetimes, fixed_interval_triggers(lifetimes, t), planned_cost, failure_cost), t)
        for t in intervals
    ]
    result, interval = min(scored, key=lambda x: x[0]["cost_per_1000_cycles"])
    return interval, result


def best_threshold(
    pred_per_engine,
    lifetimes,
    thresholds,
    persist,
    planned_cost,
    failure_cost,
    lead_time: float = 0.0,
    holding_cost_per_cycle: float = 0.0,
):
    """Threshold with the lowest cost per cycle. Returns (threshold, result_dict).

    lead_time: cycles between the trigger (part ordered) and the replacement (part arrived).
    """
    scored = [
        (
            evaluate_triggers(
                lifetimes,
                predictive_triggers(pred_per_engine, th, persist) + lead_time,
                planned_cost,
                failure_cost,
                holding_cost_per_cycle,
            ),
            th,
        )
        for th in thresholds
    ]
    result, threshold = min(scored, key=lambda x: x[0]["cost_per_1000_cycles"])
    return threshold, result
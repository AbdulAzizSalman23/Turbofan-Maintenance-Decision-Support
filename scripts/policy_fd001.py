"""Compare maintenance policies by simulated cost (HYPOTHETICAL cost units).

Run: py -3.13 scripts/policy_fd001.py

Tuning (interval, threshold): 80 non-holdout engines, using out-of-fold predictions.
Final evaluation: 20 holdout engines, predicted by a model that never saw them.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cmapss.data import add_rul, load_subset, split_units  # noqa: E402
from cmapss.policy import (  # noqa: E402
    best_fixed_interval,
    best_threshold,
    evaluate_triggers,
    oracle_triggers,
    predictive_triggers,
    run_to_failure_triggers,
)

RUL_CAP = 125
PERSIST = 3
PLANNED_COST = 1.0
FAILURE_COST_RATIOS = [2, 5, 10, 20]  # failure costs R times a planned replacement
THRESHOLDS = list(range(5, RUL_CAP + 1, 5))
INTERVALS = list(range(60, 361, 10))
SENSORS = ["s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11", "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21"]
SEED = 42

train, _, _ = load_subset(ROOT / "data" / "raw", "FD001")
train = add_rul(train).sort_values(["unit", "cycle"]).reset_index(drop=True)
train["rul_capped"] = train["rul"].clip(upper=RUL_CAP)
fit_ids, cal_ids, hold_ids = split_units(train["unit"].unique())
dev = train[train["unit"].isin(np.concatenate([fit_ids, cal_ids]))].reset_index(drop=True)
hold = train[train["unit"].isin(hold_ids)].reset_index(drop=True)


def per_engine(df, values):
    """Split a per-row array into one array per engine (cycles in order) + lifetimes."""
    groups = df.groupby("unit").indices
    units = sorted(groups)
    arrays = [np.asarray(values)[groups[u]] for u in units]
    lifetimes = np.array([df["cycle"].iloc[groups[u]].max() for u in units], dtype=float)
    return arrays, lifetimes


makers = {
    "linear": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "gradient boosting": lambda: HistGradientBoostingRegressor(random_state=SEED),
}

predictions = {}  # name -> (dev out-of-fold per engine, holdout per engine)
folds = list(GroupKFold(n_splits=5).split(dev, groups=dev["unit"]))
for name, make_model in makers.items():
    oof = np.zeros(len(dev))
    for tr_idx, va_idx in folds:
        m = make_model().fit(dev.iloc[tr_idx][SENSORS], dev.iloc[tr_idx]["rul_capped"])
        oof[va_idx] = np.clip(m.predict(dev.iloc[va_idx][SENSORS]), 0, RUL_CAP)
    final = make_model().fit(dev[SENSORS], dev["rul_capped"])
    hold_pred = np.clip(final.predict(hold[SENSORS]), 0, RUL_CAP)
    predictions[name] = (per_engine(dev, oof)[0], per_engine(hold, hold_pred)[0])

_, dev_life = per_engine(dev, np.zeros(len(dev)))
_, hold_life = per_engine(hold, np.zeros(len(hold)))

for ratio in FAILURE_COST_RATIOS:
    fail_cost = PLANNED_COST * ratio
    rows = []

    def add_row(policy, setting, dev_res, hold_res):
        rows.append(
            {
                "policy": policy,
                "tuned setting": setting,
                "dev cost/1000 cycles": "-" if dev_res is None else f"{dev_res['cost_per_1000_cycles']:.2f}",
                "HOLDOUT cost/1000 cycles": f"{hold_res['cost_per_1000_cycles']:.2f}",
                "holdout failures (of 20)": hold_res["failures"],
                "holdout wasted cycles/engine": f"{hold_res['mean_wasted_cycles']:.0f}",
            }
        )

    add_row("A. run to failure", "-", evaluate_triggers(dev_life, run_to_failure_triggers(dev_life), PLANNED_COST, fail_cost),
            evaluate_triggers(hold_life, run_to_failure_triggers(hold_life), PLANNED_COST, fail_cost))

    interval, dev_res = best_fixed_interval(dev_life, INTERVALS, PLANNED_COST, fail_cost)
    hold_res = evaluate_triggers(hold_life, np.full(len(hold_life), float(interval)), PLANNED_COST, fail_cost)
    add_row("B. fixed interval", f"every {interval} cycles", dev_res, hold_res)

    for name, (dev_preds, hold_preds) in predictions.items():
        thr, dev_res = best_threshold(dev_preds, dev_life, THRESHOLDS, PERSIST, PLANNED_COST, fail_cost)
        hold_res = evaluate_triggers(hold_life, predictive_triggers(hold_preds, thr, PERSIST), PLANNED_COST, fail_cost)
        add_row(f"C. predictive ({name})", f"RUL <= {thr} for {PERSIST} cycles", dev_res, hold_res)

    add_row("Oracle (perfect foresight)", "-", evaluate_triggers(dev_life, oracle_triggers(dev_life), PLANNED_COST, fail_cost),
            evaluate_triggers(hold_life, oracle_triggers(hold_life), PLANNED_COST, fail_cost))

    print(f"=== Failure costs {ratio}x a planned replacement (hypothetical) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print()
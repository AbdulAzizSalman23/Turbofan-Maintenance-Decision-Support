"""One-sided 90% lower bound for RUL via split-conformal calibration.

Run: py -3.13 scripts/uncertainty_fd001.py

Fit engines      -> train the model
Calibration eng. -> measure how much the model over-predicts, set the safety margin q
Holdout engines  -> check the bound ONCE (no choices are made from this result)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cmapss.conformal import conformal_quantile  # noqa: E402
from cmapss.data import add_rul, load_subset, split_units  # noqa: E402

RUL_CAP = 125
ALPHA = 0.10  # we want the true RUL to be at or above the lower bound 90% of the time
SENSORS = ["s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11", "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21"]
SEED = 42

train, _, _ = load_subset(ROOT / "data" / "raw", "FD001")
train = add_rul(train)
train["rul_capped"] = train["rul"].clip(upper=RUL_CAP)
fit_ids, cal_ids, hold_ids = split_units(train["unit"].unique())
fit = train[train["unit"].isin(fit_ids)]
cal = train[train["unit"].isin(cal_ids)]
hold = train[train["unit"].isin(hold_ids)].copy()

models = {
    "linear": make_pipeline(StandardScaler(), LinearRegression()),
    "gradient boosting": HistGradientBoostingRegressor(random_state=SEED),
}
bins = [0, 25, 50, 100, RUL_CAP + 1]
labels = ["0-24", "25-49", "50-99", "100-125"]

for name, model in models.items():
    model.fit(fit[SENSORS], fit["rul_capped"])
    pred_cal = np.clip(model.predict(cal[SENSORS]), 0, RUL_CAP)
    over = pred_cal - cal["rul_capped"].to_numpy()  # positive = predicted too LATE
    q = conformal_quantile(over, ALPHA)

    pred = np.clip(model.predict(hold[SENSORS]), 0, RUL_CAP)
    hold["lower"] = np.clip(pred - q, 0, None)
    hold["covered"] = hold["rul_capped"] >= hold["lower"]
    by_engine = hold.groupby("unit")["covered"].mean()
    by_stage = hold.groupby(pd.cut(hold["rul_capped"], bins, right=False, labels=labels), observed=True)["covered"].agg(["mean", "size"])

    print(f"=== {name} ===")
    print(f"Safety margin q = {q:.1f} cycles (lower bound = prediction - q)")
    print(f"Holdout coverage (target {1 - ALPHA:.0%}): {hold['covered'].mean():.1%}")
    print(f"Per-engine coverage: worst {by_engine.min():.0%}, median {by_engine.median():.0%}")
    print("Coverage by true remaining life (cycles):")
    print(by_stage.rename(columns={"mean": "coverage", "size": "rows"}).round(3).to_string())
    print()
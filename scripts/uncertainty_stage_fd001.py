"""Is one global safety margin enough, or do margins need to depend on the life stage?

Run: py -3.13 scripts/uncertainty_stage_fd001.py

Uses the 80 non-holdout engines only. The 20 holdout engines stay locked for the
final maintenance-policy evaluation.
Step 1: out-of-fold predictions (every engine is predicted by a model that never saw it).
Step 2: for each group of engines, margins are computed from the OTHER engines' errors
        and checked on that group. (Approximation: the models behind those errors had
        seen the checked group; the effect is small but not zero.)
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
from cmapss.conformal import conformal_quantile, margin_for, stage_quantiles  # noqa: E402
from cmapss.data import add_rul, load_subset, split_units  # noqa: E402

RUL_CAP = 125
ALPHA = 0.10
EDGES = [0, 25, 50, 100, RUL_CAP + 1]
LABELS = ["0-24", "25-49", "50-99", "100-125"]
SENSORS = ["s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11", "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21"]
SEED = 42

train, _, _ = load_subset(ROOT / "data" / "raw", "FD001")
train = add_rul(train)
train["rul_capped"] = train["rul"].clip(upper=RUL_CAP)
fit_ids, cal_ids, _hold_ids = split_units(train["unit"].unique())
dev = train[train["unit"].isin(np.concatenate([fit_ids, cal_ids]))].reset_index(drop=True)

models = {
    "linear": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "gradient boosting": lambda: HistGradientBoostingRegressor(random_state=SEED),
}
folds = list(GroupKFold(n_splits=5).split(dev, groups=dev["unit"]))

for name, make_model in models.items():
    pred = np.zeros(len(dev))
    for tr_idx, va_idx in folds:
        model = make_model().fit(dev.iloc[tr_idx][SENSORS], dev.iloc[tr_idx]["rul_capped"])
        pred[va_idx] = np.clip(model.predict(dev.iloc[va_idx][SENSORS]), 0, RUL_CAP)
    over = pred - dev["rul_capped"].to_numpy()  # positive = predicted too LATE

    margin_global = np.zeros(len(dev))
    margin_stage = np.zeros(len(dev))
    for tr_idx, va_idx in folds:  # margins from the other engines, checked on this group
        q_global = conformal_quantile(over[tr_idx], ALPHA)
        qs = stage_quantiles(pred[tr_idx], over[tr_idx], EDGES, ALPHA)
        qs = np.where(np.isinf(qs), q_global, qs)
        margin_global[va_idx] = q_global
        margin_stage[va_idx] = margin_for(pred[va_idx], qs, EDGES)

    truth = dev["rul_capped"].to_numpy()
    res = dev[["unit"]].copy()
    res["true_stage"] = pd.cut(truth, EDGES, right=False, labels=LABELS)
    res["informative"] = truth < 100  # stages where the cap does not make coverage trivial
    res["global"] = truth >= np.clip(pred - margin_global, 0, None)
    res["stage"] = truth >= np.clip(pred - margin_stage, 0, None)

    print(f"=== {name} ({dev['unit'].nunique()} engines, out-of-fold) ===")
    summary = pd.DataFrame(
        {
            "overall coverage": [res["global"].mean(), res["stage"].mean()],
            "coverage, true RUL < 100": [
                res.loc[res["informative"], "global"].mean(),
                res.loc[res["informative"], "stage"].mean(),
            ],
            "worst engine": [
                res.groupby("unit")["global"].mean().min(),
                res.groupby("unit")["stage"].mean().min(),
            ],
            "mean margin (cycles)": [margin_global.mean(), margin_stage.mean()],
        },
        index=["one global margin", "margin per stage"],
    )
    print(summary.round(3).to_string())
    print("\nCoverage by true remaining life:")
    print(res.groupby("true_stage", observed=True)[["global", "stage"]].mean().round(3).to_string())
    print()
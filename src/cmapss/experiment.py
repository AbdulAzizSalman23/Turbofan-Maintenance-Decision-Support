"""Shared set-up for the maintenance experiments: engines, splits and RUL predictions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import add_rul, load_subset, split_units

RUL_CAP = 125
SENSORS = ["s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11", "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21"]
SEED = 42

MODEL_MAKERS = {
    "linear": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "gradient boosting": lambda: HistGradientBoostingRegressor(random_state=SEED),
}


def _per_engine(df, values):
    """Split a per-row array into one array per engine (cycles in order) + lifetimes."""
    groups = df.groupby("unit").indices
    units = sorted(groups)
    arrays = [np.asarray(values)[groups[u]] for u in units]
    lifetimes = np.array([df["cycle"].iloc[groups[u]].max() for u in units], dtype=float)
    return arrays, lifetimes


def prepare(root: Path, subset: str = "FD001"):
    """Return dev (80 engines) and holdout (20 engines) predictions per model.

    Dev predictions are out-of-fold (each engine predicted by a model that never saw it).
    Holdout predictions come from a model trained on all dev engines.
    Returns: dict with 'dev_life', 'hold_life' and 'preds'[model] = (dev_list, hold_list).
    """
    train, _, _ = load_subset(Path(root) / "data" / "raw", subset)
    train = add_rul(train).sort_values(["unit", "cycle"]).reset_index(drop=True)
    train["rul_capped"] = train["rul"].clip(upper=RUL_CAP)
    fit_ids, cal_ids, hold_ids = split_units(train["unit"].unique())
    dev = train[train["unit"].isin(np.concatenate([fit_ids, cal_ids]))].reset_index(drop=True)
    hold = train[train["unit"].isin(hold_ids)].reset_index(drop=True)

    folds = list(GroupKFold(n_splits=5).split(dev, groups=dev["unit"]))
    preds = {}
    for name, make_model in MODEL_MAKERS.items():
        oof = np.zeros(len(dev))
        for tr_idx, va_idx in folds:
            m = make_model().fit(dev.iloc[tr_idx][SENSORS], dev.iloc[tr_idx]["rul_capped"])
            oof[va_idx] = np.clip(m.predict(dev.iloc[va_idx][SENSORS]), 0, RUL_CAP)
        final = make_model().fit(dev[SENSORS], dev["rul_capped"])
        hold_pred = np.clip(final.predict(hold[SENSORS]), 0, RUL_CAP)
        preds[name] = (_per_engine(dev, oof)[0], _per_engine(hold, hold_pred)[0])
    return {
        "dev_life": _per_engine(dev, np.zeros(len(dev)))[1],
        "hold_life": _per_engine(hold, np.zeros(len(hold)))[1],
        "preds": preds,
    }
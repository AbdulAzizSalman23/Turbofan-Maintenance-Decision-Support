"""Does smoothing sensors over the last few cycles help? (fit engines only, 5-fold CV)

Run: py -3.13 scripts/window_fd001.py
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
from cmapss.features import add_trailing_mean  # noqa: E402
from cmapss.metrics import mae, nasa_score, rmse  # noqa: E402

RUL_CAP = 125
SENSORS = ["s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11", "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21"]
WINDOWS = [1, 5, 10, 20, 30]
SEED = 42

train, _, _ = load_subset(ROOT / "data" / "raw", "FD001")
train = add_rul(train)
fit_ids, _, _ = split_units(train["unit"].unique())
fit = train[train["unit"].isin(fit_ids)].reset_index(drop=True)
fit["rul_capped"] = fit["rul"].clip(upper=RUL_CAP)

models = {
    "linear": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "gradient boosting": lambda: HistGradientBoostingRegressor(random_state=SEED),
}
folds = list(GroupKFold(n_splits=5).split(fit, groups=fit["unit"]))

rows = []
reference = {}  # window-1 RMSE per fold, for a paired comparison
for window in WINDOWS:
    data = add_trailing_mean(fit, SENSORS, window)
    cols = [f"{s}_m{window}" for s in SENSORS]
    for model_name, make_model in models.items():
        rm, ma, ns = [], [], []
        for tr_idx, va_idx in folds:
            tr, va = data.iloc[tr_idx], data.iloc[va_idx]
            model = make_model().fit(tr[cols], tr["rul_capped"])
            pred = np.clip(model.predict(va[cols]), 0, RUL_CAP)
            rm.append(rmse(va["rul_capped"], pred))
            ma.append(mae(va["rul_capped"], pred))
            ns.append(nasa_score(va["rul_capped"], pred) / len(va))
        if window == 1:
            reference[model_name] = rm
        paired = np.array(rm) - np.array(reference[model_name])
        rows.append(
            {
                "model": model_name,
                "window": window,
                "RMSE": f"{np.mean(rm):.1f} +/- {np.std(rm):.1f}",
                "MAE": f"{np.mean(ma):.1f}",
                "NASA/row": f"{np.mean(ns):.2f}",
                "RMSE change vs window 1": f"{paired.mean():+.1f} (folds better: {(paired < 0).sum()}/5)",
            }
        )

print(f"Fit engines only, RUL capped at {RUL_CAP}, 14 sensors smoothed over the last N cycles.\n")
print(pd.DataFrame(rows).to_string(index=False))
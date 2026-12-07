"""First RUL baselines on FD001, judged by cross-validation over FIT engines only.

Run: py -3.13 scripts/baseline_fd001.py
The calibration and holdout engines and the official test files are NOT used here.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cmapss.data import add_rul, load_subset, split_units  # noqa: E402
from cmapss.metrics import mae, nasa_score, rmse  # noqa: E402

# ---- choices we made (documented, easy to change) ---------------------------
RUL_CAP = 125  # early in life nothing distinguishes RUL 300 from RUL 200; cap the target
CORE = ["s_2", "s_3", "s_4", "s_7", "s_8", "s_11", "s_12", "s_13", "s_15", "s_17", "s_20", "s_21"]
DOUBTFUL = ["s_9", "s_14"]  # trend direction differs between engines
SEED = 42
# -----------------------------------------------------------------------------

train, _, _ = load_subset(ROOT / "data" / "raw", "FD001")
train = add_rul(train)
fit_ids, _, _ = split_units(train["unit"].unique())
fit = train[train["unit"].isin(fit_ids)].reset_index(drop=True)
fit["rul_capped"] = fit["rul"].clip(upper=RUL_CAP)

candidates = {
    "1. constant (training mean)": (DummyRegressor(), ["cycle"]),
    "2. age only (cycle) + linear": (make_pipeline(StandardScaler(), LinearRegression()), ["cycle"]),
    "3. 12 sensors + linear": (make_pipeline(StandardScaler(), LinearRegression()), CORE),
    "4. 12 sensors + random forest": (
        RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        CORE,
    ),
    "5. 12 sensors + gradient boosting": (HistGradientBoostingRegressor(random_state=SEED), CORE),
    "6. 14 sensors + gradient boosting": (
        HistGradientBoostingRegressor(random_state=SEED),
        CORE + DOUBTFUL,
    ),
}

folds = list(GroupKFold(n_splits=5).split(fit, groups=fit["unit"]))  # whole engines per fold
rows = []
for name, (model, cols) in candidates.items():
    scores = {"rmse": [], "mae": [], "nasa": []}
    for tr_idx, va_idx in folds:
        tr, va = fit.iloc[tr_idx], fit.iloc[va_idx]
        model.fit(tr[cols], tr["rul_capped"])
        pred = np.clip(model.predict(va[cols]), 0, RUL_CAP)
        truth = va["rul_capped"]
        scores["rmse"].append(rmse(truth, pred))
        scores["mae"].append(mae(truth, pred))
        scores["nasa"].append(nasa_score(truth, pred) / len(va))  # per-row, so sizes compare
    rows.append(
        {
            "model": name,
            "RMSE": f"{np.mean(scores['rmse']):.1f} +/- {np.std(scores['rmse']):.1f}",
            "MAE": f"{np.mean(scores['mae']):.1f} +/- {np.std(scores['mae']):.1f}",
            "NASA score per row": f"{np.mean(scores['nasa']):.2f}",
        }
    )

print(f"Target: RUL capped at {RUL_CAP}. 5-fold CV over {fit['unit'].nunique()} fit engines.")
print("Metrics are over ALL cycles of the validation engines (not the last-cycle test metric).\n")
print(pd.DataFrame(rows).to_string(index=False))
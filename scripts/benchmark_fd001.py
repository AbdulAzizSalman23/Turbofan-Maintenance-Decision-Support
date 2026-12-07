"""One-time evaluation on the OFFICIAL FD001 test files (last recorded cycle of each engine).

Run: py -3.13 scripts/benchmark_fd001.py

Settings were fixed before this step (14 sensors, RUL cap 125, no smoothing).
Models are trained on all 100 training engines. Do not change any setting because
of this result.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cmapss.data import add_rul, load_subset  # noqa: E402
from cmapss.experiment import MODEL_MAKERS, RUL_CAP, SENSORS  # noqa: E402
from cmapss.metrics import mae, nasa_score, rmse  # noqa: E402

train, test, rul = load_subset(ROOT / "data" / "raw", "FD001")
train = add_rul(train)
train["rul_capped"] = train["rul"].clip(upper=RUL_CAP)

last = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1).set_index("unit")
truth_raw = rul.loc[last.index, "rul"].to_numpy(dtype=float)
truth_cap = np.minimum(truth_raw, RUL_CAP)

rows = []
for name, make_model in MODEL_MAKERS.items():
    model = make_model().fit(train[SENSORS], train["rul_capped"])
    pred = np.clip(model.predict(last[SENSORS]), 0, RUL_CAP)
    rows.append(
        {
            "model": name,
            "RMSE (true RUL as given)": round(rmse(truth_raw, pred), 1),
            "RMSE (true RUL capped at 125)": round(rmse(truth_cap, pred), 1),
            "MAE (capped)": round(mae(truth_cap, pred), 1),
            "NASA score (capped, sum over 100 engines)": round(nasa_score(truth_cap, pred)),
        }
    )

print(f"Official FD001 test set: {len(last)} engines, prediction at each engine's last recorded cycle.\n")
print(pd.DataFrame(rows).to_string(index=False))
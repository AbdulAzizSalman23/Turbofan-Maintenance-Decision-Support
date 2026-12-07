"""Run: py -3.13 scripts/check_sensors.py

For a few sensors, count how many fit engines show a rising trend, a falling
trend, or no measurable trend (sensor flat inside that engine).
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore", message="An input array is constant")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cmapss.data import add_rul, load_subset, split_units  # noqa: E402

train, _, _ = load_subset(ROOT / "data" / "raw", "FD001")
train = add_rul(train)
fit_ids, _, _ = split_units(train["unit"].unique())
fit = train[train["unit"].isin(fit_ids)]

rows = []
for sensor in ["s_6", "s_9", "s_14", "s_11"]:
    trend = fit.groupby("unit")[[sensor, "cycle"]].apply(
        lambda g: g[sensor].corr(g["cycle"], method="spearman")
    )
    rows.append(
        {
            "sensor": sensor,
            "rising": int((trend > 0.3).sum()),
            "falling": int((trend < -0.3).sum()),
            "weak_trend": int((trend.abs() <= 0.3).sum()),
            "flat_in_engine": int(trend.isna().sum()),
            "distinct_values": int(fit[sensor].nunique()),
        }
    )
print(pd.DataFrame(rows).to_string(index=False))
"""Exploratory analysis of FD001 using ONLY the 'fit' engines.
"""
import math
import sys
import warnings
from pathlib import Path

import matplotlib

warnings.filterwarnings("ignore", message="An input array is constant")
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cmapss.data import SENSOR_COLS, add_rul, load_subset, split_units  # noqa: E402

out_dir = ROOT / "results"
out_dir.mkdir(exist_ok=True)

train, _, _ = load_subset(ROOT / "data" / "raw", "FD001")
train = add_rul(train)
fit_ids, _, _ = split_units(train["unit"].unique())
fit = train[train["unit"].isin(fit_ids)]  # holdout/calibration engines are never touched here

# --- 1. How long do engines live? -------------------------------------------
lifetimes = fit.groupby("unit")["cycle"].max()
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(lifetimes, bins=15, color="#4C72B0", edgecolor="white")
ax.set_xlabel("Engine lifetime (cycles until failure)")
ax.set_ylabel("Number of engines")
ax.set_title("Engine lifetimes, fit group (60 engines)")
fig.tight_layout()
fig.savefig(out_dir / "fig_lifetimes.png", dpi=150)
plt.close(fig)

# --- 2. Which sensors move as the engine wears out? -------------------------
varying = [c for c in SENSOR_COLS if fit[c].nunique() > 1]
print(f"{len(varying)} sensors vary in the fit group: {varying}\n")

# Within each engine: does the sensor drift up or down with age?
# Spearman = +1 steadily rising, -1 steadily falling, ~0 no trend.
per_engine = fit.groupby("unit")[varying + ["cycle"]].apply(
    lambda g: g[varying].corrwith(g["cycle"], method="spearman")
)
ranking = pd.DataFrame(
    {
        "median_trend": per_engine.median(),  # typical drift direction/strength
        "share_same_sign": per_engine.apply(  # how consistent across engines
            lambda col: max((col > 0).mean(), (col < 0).mean())
        ),
    }
)
ranking["abs_trend"] = ranking["median_trend"].abs()
ranking = ranking.sort_values("abs_trend", ascending=False).round(3)
ranking.to_csv(out_dir / "sensor_ranking.csv")
print(ranking.to_string())

# --- 3. Look at the sensors with the picture ---------------------------------
sample_ids = list(fit_ids[:6])
n_rows = math.ceil(len(ranking) / 3)
fig, axes = plt.subplots(n_rows, 3, figsize=(12, 2.6 * n_rows), sharex=True, squeeze=False)
for ax in axes.ravel()[len(ranking):]:
    ax.axis("off")
for ax, sensor in zip(axes.ravel(), ranking.index):
    for unit in sample_ids:
        g = fit[fit["unit"] == unit]
        ax.plot(g["rul"], g[sensor], lw=0.8, alpha=0.8)
    ax.set_title(f"{sensor}  (trend {ranking.loc[sensor, 'median_trend']:+.2f})", fontsize=10)
    ax.invert_xaxis()  # failure (RUL = 0) on the right
for ax in axes[-1]:
    ax.set_xlabel("Cycles before failure")
fig.suptitle("Sensor readings of 6 fit engines, aligned at failure", y=0.995)
fig.tight_layout()
fig.savefig(out_dir / "fig_sensor_trends.png", dpi=130)
plt.close(fig)
print("\nSaved figures and sensor_ranking.csv in results/")
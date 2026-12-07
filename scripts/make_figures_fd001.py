"""Create the three README figures in docs/.

Run: py -3.13 scripts/make_figures_fd001.py
All costs are HYPOTHETICAL units. Thresholds/intervals are tuned on the 80 dev engines;
every plotted result is measured on the 20 holdout engines.
"""
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cmapss.experiment import RUL_CAP, prepare  # noqa: E402
from cmapss.policy import (  # noqa: E402
    best_fixed_interval,
    best_threshold,
    evaluate_triggers,
    fixed_interval_triggers,
    oracle_triggers,
    predictive_triggers,
)

PERSIST, PLANNED, HOLDING = 3, 1.0, 0.001
THRESHOLDS = list(range(5, 2 * RUL_CAP + 1, 5))
INTERVALS = list(range(60, 361, 10))
BLUE, ORANGE, GREY = "#2F6DB5", "#E08A1E", "#8A8F98"

out_dir = ROOT / "docs"
out_dir.mkdir(exist_ok=True)
data = prepare(ROOT)
dev_life, hold_life = data["dev_life"], data["hold_life"]
dev_preds, hold_preds = data["preds"]["gradient boosting"]

# --- Figure 1: policy cost for different failure-cost assumptions -------------
ratios = [2, 5, 10, 20]
series = {"Fixed interval": [], "Predictive (gradient boosting)": [], "Oracle (perfect foresight)": []}
for r in ratios:
    fail = PLANNED * r
    interval, _ = best_fixed_interval(dev_life, INTERVALS, PLANNED, fail)
    thr, _ = best_threshold(dev_preds, dev_life, THRESHOLDS, PERSIST, PLANNED, fail)
    series["Fixed interval"].append(
        evaluate_triggers(hold_life, fixed_interval_triggers(hold_life, interval), PLANNED, fail)["cost_per_1000_cycles"]
    )
    series["Predictive (gradient boosting)"].append(
        evaluate_triggers(hold_life, predictive_triggers(hold_preds, thr, PERSIST), PLANNED, fail)["cost_per_1000_cycles"]
    )
    series["Oracle (perfect foresight)"].append(
        evaluate_triggers(hold_life, oracle_triggers(hold_life), PLANNED, fail)["cost_per_1000_cycles"]
    )
fig, ax = plt.subplots(figsize=(7.5, 4.2))
width = 0.26
for k, (label, color) in enumerate(zip(series, (GREY, BLUE, ORANGE))):
    pos = np.arange(len(ratios)) + (k - 1) * width
    bars = ax.bar(pos, series[label], width, label=label, color=color)
    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
ax.set_xticks(np.arange(len(ratios)), [f"{r}x" for r in ratios])
ax.set_xlabel("Cost of a failure, as a multiple of a planned replacement (hypothetical)")
ax.set_ylabel("Cost per 1,000 operating cycles")
ax.set_title("Simulated maintenance cost on 20 holdout engines\n(run-to-failure omitted: about 10 to 97 units)", fontsize=10)
ax.set_ylim(0, max(series["Fixed interval"]) * 1.3)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
fig.tight_layout()
fig.savefig(out_dir / "fig_policy_cost.png", dpi=150)
plt.close(fig)

# --- Figure 2: spare-parts lead time ------------------------------------------
leads = [0, 15, 30, 45, 60]
fail = PLANNED * 5
s1, s2 = [], []
for lead in leads:
    thr, _ = best_threshold(dev_preds, dev_life, THRESHOLDS, PERSIST, PLANNED, fail, lead, 0.0)
    s1.append(evaluate_triggers(hold_life, predictive_triggers(hold_preds, thr, PERSIST) + lead, PLANNED, fail)["cost_per_1000_cycles"])
    thr, _ = best_threshold(dev_preds, dev_life, THRESHOLDS, PERSIST, PLANNED, fail, 0, HOLDING)
    s2.append(evaluate_triggers(hold_life, predictive_triggers(hold_preds, thr, PERSIST), PLANNED, fail, HOLDING)["cost_per_1000_cycles"])
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(leads, s1, marker="o", color=BLUE, label="Order the part when the trigger fires")
ax.plot(leads, s2, marker="s", color=ORANGE, label="Keep a spare in stock (holding cost 0.001 per cycle)")
ax.set_xlabel("Spare-part lead time (cycles)")
ax.set_ylabel("Cost per 1,000 operating cycles")
ax.set_title("When does holding a spare pay off? (hypothetical costs, failure = 5x)", fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(out_dir / "fig_leadtime.png", dpi=150)
plt.close(fig)

# --- Figure 3: one holdout engine, prediction versus truth ---------------------
thr, _ = best_threshold(dev_preds, dev_life, THRESHOLDS, PERSIST, PLANNED, fail)
engine = 0
preds = hold_preds[engine]
life = int(hold_life[engine])
cycles = np.arange(1, life + 1)
true_rul = np.minimum(life - cycles, RUL_CAP)
trigger = predictive_triggers([preds], thr, PERSIST)[0]
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(cycles, true_rul, color=GREY, label="True RUL (capped at 125)")
ax.plot(cycles, preds, color=BLUE, lw=1, label="Predicted RUL")
ax.axhline(thr, color=ORANGE, ls="--", lw=1, label=f"Trigger threshold ({thr} cycles)")
if np.isfinite(trigger):
    ax.axvline(trigger, color=ORANGE, lw=1)
    ax.annotate("maintenance triggered", (trigger - 3, RUL_CAP * 0.9), ha="right", fontsize=8, color=ORANGE)
ax.set_xlabel("Operating cycle")
ax.set_ylabel("Remaining useful life (cycles)")
ax.set_title(f"Holdout engine example: engine fails at cycle {life}", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="center left")
fig.tight_layout()
fig.savefig(out_dir / "fig_engine_example.png", dpi=150)
plt.close(fig)
print("Saved fig_policy_cost.png, fig_leadtime.png, fig_engine_example.png in docs/")
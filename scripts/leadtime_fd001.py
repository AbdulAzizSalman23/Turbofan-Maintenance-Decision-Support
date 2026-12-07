"""Spare-parts lead time: order the part when the trigger fires, or keep a spare in stock?

Run: py -3.13 scripts/leadtime_fd001.py

Strategy S1 "order on trigger": no stock, the part arrives LEAD cycles after the trigger.
Strategy S2 "spare in stock":   replace immediately at the trigger, but pay a holding cost
                                for every cycle the spare sits in stock.
HYPOTHETICAL costs: planned replacement = 1, failure = 5, holding = 0.001 per cycle.
Thresholds are tuned on the 80 dev engines; the 20 holdout engines are the final check.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cmapss.experiment import RUL_CAP, prepare  # noqa: E402
from cmapss.policy import best_threshold, evaluate_triggers, predictive_triggers  # noqa: E402

PERSIST = 3
PLANNED, FAILURE, HOLDING = 1.0, 5.0, 0.001
LEAD_TIMES = [0, 15, 30, 60]
THRESHOLDS = list(range(5, 2 * RUL_CAP + 1, 5))  # allow thresholds above the cap = "always trigger"

data = prepare(ROOT)
rows = []
for lead in LEAD_TIMES:
    for model, (dev_preds, hold_preds) in data["preds"].items():
        for strategy, lt, hold_cost in (("S1 order on trigger", lead, 0.0), ("S2 spare in stock", 0, HOLDING)):
            thr, dev_res = best_threshold(
                dev_preds, data["dev_life"], THRESHOLDS, PERSIST, PLANNED, FAILURE, lt, hold_cost
            )
            trig = predictive_triggers(hold_preds, thr, PERSIST) + lt
            res = evaluate_triggers(data["hold_life"], trig, PLANNED, FAILURE, hold_cost)
            rows.append(
                {
                    "lead time": lead,
                    "model": model,
                    "strategy": strategy,
                    "RUL <= ": thr,
                    "dev cost/1000": f"{dev_res['cost_per_1000_cycles']:.2f}",
                    "HOLDOUT cost/1000": f"{res['cost_per_1000_cycles']:.2f}",
                    "holdout failures": res["failures"],
                    "wasted cycles": f"{res['mean_wasted_cycles']:.0f}",
                }
            )

print("Costs are hypothetical units. Failure = 5x planned replacement; holding = 0.001 per cycle.\n")
print(pd.DataFrame(rows).to_string(index=False))
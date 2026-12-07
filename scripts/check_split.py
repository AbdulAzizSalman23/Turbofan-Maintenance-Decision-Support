import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cmapss.data import add_rul, load_subset, split_units  # noqa: E402

raw = Path(__file__).resolve().parents[1] / "data" / "raw"
train, test, rul = load_subset(raw, "FD001")
train = add_rul(train)

print("RUL of the first and last 3 rows of engine 1:")
engine1 = train[train["unit"] == 1]
print(engine1[["unit", "cycle", "rul"]].head(3).to_string(index=False))
print(engine1[["unit", "cycle", "rul"]].tail(3).to_string(index=False))

fit, calibration, holdout = split_units(train["unit"].unique())
print("\nEngines per group:", len(fit), len(calibration), len(holdout))
print("Holdout engine IDs:", [int(u) for u in holdout])
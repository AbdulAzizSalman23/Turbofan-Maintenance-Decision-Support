"""Load and audit the NASA C-MAPSS turbofan files (simulated data)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OP_COLS = [f"op_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *OP_COLS, *SENSOR_COLS]  # 2 + 3 + 21 = 26


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    return df


def load_subset(raw_dir: str | Path, subset: str = "FD001"):
    """Return (train, test, rul). rul is indexed by test unit id (1-based)."""
    raw = Path(raw_dir)
    train = _read_table(raw / f"train_{subset}.txt")
    test = _read_table(raw / f"test_{subset}.txt")
    rul_path = raw / f"RUL_{subset}.txt"
    if not rul_path.exists():
        raise FileNotFoundError(f"Missing file: {rul_path}")
    rul = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul"])
    rul.index = pd.RangeIndex(1, len(rul) + 1, name="unit")
    return train, test, rul


def audit(train: pd.DataFrame, test: pd.DataFrame, rul: pd.DataFrame) -> dict:
    """First data-quality checks. Returns a dict and never modifies the data."""
    feature_cols = OP_COLS + SENSOR_COLS
    report: dict = {}
    for name, df in (("train", train), ("test", test)):
        lengths = df.groupby("unit")["cycle"].agg(["min", "max", "count"])
        report[name] = {
            "rows": len(df),
            "units": int(df["unit"].nunique()),
            "missing_values": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "cycles_start_at_1": bool((lengths["min"] == 1).all()),
            "cycles_contiguous": bool((lengths["max"] == lengths["count"]).all()),
            "life_min_mean_max": (
                int(lengths["max"].min()),
                round(float(lengths["max"].mean()), 1),
                int(lengths["max"].max()),
            ),
        }
    report["constant_columns"] = [c for c in feature_cols if train[c].nunique() == 1]
    report["rul_rows_match_test_units"] = len(rul) == test["unit"].nunique()
    report["rul_min_max"] = (int(rul["rul"].min()), int(rul["rul"].max()))
    return report


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'rul' column to a training table: cycles left until that engine fails.

    Training engines run until failure, so for every row:
    rul = (last cycle of that engine) - (current cycle).
    """
    out = df.copy()
    out["rul"] = out.groupby("unit")["cycle"].transform("max") - out["cycle"]
    return out


def split_units(units, fractions=(0.6, 0.2, 0.2), seed: int = 42):
    """Split engine IDs (not rows) into three groups that never overlap.

    Returns three sorted arrays: (fit, calibration, holdout).
    The same seed always gives the same split.
    """
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must add up to 1")
    ids = np.array(sorted(set(units)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_first = int(round(len(ids) * fractions[0]))
    n_second = int(round(len(ids) * fractions[1]))
    first = ids[:n_first]
    second = ids[n_first : n_first + n_second]
    third = ids[n_first + n_second :]
    return np.sort(first), np.sort(second), np.sort(third)
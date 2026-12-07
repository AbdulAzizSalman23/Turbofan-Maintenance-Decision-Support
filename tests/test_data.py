import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cmapss.data import add_rul, split_units  # noqa: E402


def make_tiny_table() -> pd.DataFrame:
    """Three made-up engines with 3, 5 and 4 cycles (not NASA data)."""
    rows = []
    for unit, n_cycles in ((1, 3), (2, 5), (3, 4)):
        for cycle in range(1, n_cycles + 1):
            rows.append({"unit": unit, "cycle": cycle})
    return pd.DataFrame(rows)


def test_rul_is_zero_at_last_cycle():
    df = add_rul(make_tiny_table())
    last = df.groupby("unit").tail(1)
    assert (last["rul"] == 0).all()


def test_rul_drops_by_one_each_cycle():
    df = add_rul(make_tiny_table())
    for _, g in df.groupby("unit"):
        assert (g["rul"].diff().dropna() == -1).all()


def test_add_rul_does_not_change_input():
    df = make_tiny_table()
    add_rul(df)
    assert "rul" not in df.columns


def test_split_is_disjoint_and_complete():
    units = range(1, 101)
    a, b, c = split_units(units)
    assert len(a) == 60 and len(b) == 20 and len(c) == 20
    assert not (set(a) & set(b)) and not (set(a) & set(c)) and not (set(b) & set(c))
    assert set(a) | set(b) | set(c) == set(units)


def test_split_is_reproducible():
    first = split_units(range(1, 101), seed=7)
    second = split_units(range(1, 101), seed=7)
    assert all((x == y).all() for x, y in zip(first, second))
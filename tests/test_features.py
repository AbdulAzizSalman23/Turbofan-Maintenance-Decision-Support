import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cmapss.features import add_trailing_mean  # noqa: E402


def tiny() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unit": [1, 1, 1, 1, 2, 2, 2],
            "cycle": [1, 2, 3, 4, 1, 2, 3],
            "s_2": [10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 300.0],
        }
    )


def test_trailing_mean_values():
    out = add_trailing_mean(tiny(), ["s_2"], window=2)
    assert out["s_2_m2"].tolist() == [10.0, 15.0, 25.0, 35.0, 100.0, 150.0, 250.0]


def test_engines_do_not_mix():
    out = add_trailing_mean(tiny(), ["s_2"], window=3)
    first_of_engine_2 = out[(out["unit"] == 2) & (out["cycle"] == 1)]["s_2_m3"].iloc[0]
    assert first_of_engine_2 == 100.0  # not influenced by engine 1


def test_future_values_do_not_change_the_past():
    a = tiny()
    b = tiny()
    b.loc[(b["unit"] == 1) & (b["cycle"] == 4), "s_2"] = 9999.0  # change the future
    fa = add_trailing_mean(a, ["s_2"], window=3)
    fb = add_trailing_mean(b, ["s_2"], window=3)
    early = fa["cycle"] <= 3
    assert fa.loc[early & (fa["unit"] == 1), "s_2_m3"].tolist() == pytest.approx(
        fb.loc[early & (fb["unit"] == 1), "s_2_m3"].tolist()
    )


def test_window_one_equals_raw():
    out = add_trailing_mean(tiny(), ["s_2"], window=1)
    assert out["s_2_m1"].tolist() == out["s_2"].tolist()
"""Features built from an engine's own past readings."""
from __future__ import annotations

import pandas as pd


def add_trailing_mean(df: pd.DataFrame, cols: list[str], window: int) -> pd.DataFrame:
    """Return a copy of df with smoothed versions of `cols`: '<col>_m<window>'.

    Each value is the average of that sensor over the last `window` cycles of
    the SAME engine, including the current cycle. It never looks at future
    cycles and never mixes engines. In an engine's first cycles, fewer than
    `window` readings exist, so the average uses what is available.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    out = df.sort_values(["unit", "cycle"]).copy()
    smoothed = out.groupby("unit")[cols].transform(
        lambda s: s.rolling(window, min_periods=1).mean()
    )
    smoothed.columns = [f"{c}_m{window}" for c in cols]
    return pd.concat([out, smoothed], axis=1)
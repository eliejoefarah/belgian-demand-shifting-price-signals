import numpy as np
import pandas as pd
import pytest

from price_signals.empirical_mef import binned_slope, bins


def test_binned_slope_recovers_group_slopes():
    rng = np.random.default_rng(1)
    dx = pd.Series(rng.normal(size=400))
    g = pd.Series(np.where(np.arange(400) < 200, "a", "b"))
    dy = dx * np.where(g == "a", 0.4, 0.8)
    r = binned_slope(dy, dx, g)
    assert r.loc["a", "slope"] == pytest.approx(0.4) and r.loc["b", "slope"] == pytest.approx(0.8)
    assert r.loc["a", "r2"] == pytest.approx(1.0) and r.loc["a", "n"] == 200


def test_bins_use_brussels_time_and_meteorological_seasons():
    idx = pd.DatetimeIndex(["2023-01-01 23:00", "2023-06-15 10:00"], tz="UTC")
    b = bins(idx)
    assert b["hour"].tolist() == [0, 12] and b["season"].tolist() == ["DJF", "JJA"]

import numpy as np
import pandas as pd
import pytest

from price_signals.response_shares import slope_shares


def test_slope_shares_recovers_known_split_and_drops_nan():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(size=200))
    cats = pd.DataFrame({"a": 0.6 * r, "b": 0.4 * r})
    cats.iloc[5, 0] = np.nan
    s = slope_shares(cats, r)
    assert s["a"] == pytest.approx(60.0) and s["b"] == pytest.approx(40.0)

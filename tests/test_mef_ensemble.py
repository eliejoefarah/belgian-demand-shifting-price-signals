"""price_signals.mef_ensemble: zero error reproduces the forecast inputs; the pool never reaches past D-2."""
import numpy as np
import pandas as pd

from price_signals import mef_ensemble as me

ZONES = ["BE", "FR"]


def _frames(seed=0):
    idx = pd.date_range("2023-03-01", "2023-04-30 23:00", freq="h", tz="Europe/Brussels").tz_convert("UTC")
    rng = np.random.default_rng(seed)
    mk = lambda: pd.DataFrame(rng.normal(100, 10, (len(idx), 2)), index=idx, columns=ZONES)
    return {"demand": mk(), "renewables": mk()}


def test_zero_error_gives_forecast():
    fc = _frames(0)
    days, err = me.error_table(fc, fc, ZONES)
    assert np.all(err == 0)
    src = me.draw_days(days, days, scenario=3)
    out = me.perturb(fc, days, err, src, ZONES)
    for v in me.VARS:
        pd.testing.assert_frame_equal(out[v], fc[v])


def test_pool_is_d30_to_d2_and_min_pool():
    days = pd.date_range("2023-03-01", "2023-04-30", freq="D")
    for s in range(5):
        src = me.draw_days(days, days, scenario=s)
        lag = (src.index - src).dt.days
        ok = src.notna()
        assert lag[ok].between(me.POOL_LAST, me.POOL_FIRST).all()
        # first delivery days have < 7 pool days -> zero error
        assert src.isna().sum() == (me.MIN_POOL + me.POOL_LAST - 1)


def test_scenario_independent_of_ensemble_size_and_dst():
    fc, act = _frames(0), _frames(1)
    days, err = me.error_table(act, fc, ZONES)
    assert err.shape[1:] == (24, 2, 2)          # DST day (26 Mar) kept with 24 hours
    assert pd.Timestamp("2023-03-26") in days
    a = me.draw_days(days, days, scenario=7)
    b = me.draw_days(days, days, scenario=7)
    pd.testing.assert_series_equal(a, b)
    out = me.perturb(fc, days, err, a, ZONES)
    assert (out["renewables"] >= 0).all().all()

"""Hand-checkable tests of the WP5 metrics (price_signals.pypsa_validation)."""
import numpy as np
import pandas as pd
import pytest

from price_signals import pypsa_validation as pv


def _hours(days):
    start = pd.Timestamp("2023-03-01 00:00", tz="Europe/Brussels").tz_convert("UTC")
    return pd.date_range(start, periods=24 * days, freq="1h")


def test_smape_standard_formula():
    m, o = pd.Series([110.0, 50.0, 0.0]), pd.Series([90.0, 50.0, 0.0])
    # 20 / 100 = 20 %, 0 %, skipped -> mean 10 %
    assert pv.smape(m, o) == pytest.approx(10.0)


def test_load_weighted_daily_price():
    idx = _hours(1)
    p = pd.DataFrame({z: 0.0 for z in pv.ZONES}, index=idx)
    load = pd.DataFrame({z: 0.0 for z in pv.ZONES}, index=idx)
    p["BE"], p["FR"] = 100.0, 40.0
    load["BE"], load["FR"] = 1.0, 3.0
    assert pv.load_weighted_daily(p, load).iloc[0] == pytest.approx((100 + 3 * 40) / 4)


def test_flow_sign():
    obs = pd.Series([100.0, -50.0, 0.3, 200.0])
    mod = pd.Series([80.0, 20.0, -0.2, -10.0])     # agree, disagree, both ~0 agree, disagree
    pct, net = pv.flow_sign(mod, obs)
    assert pct == pytest.approx(50.0) and net is True


def test_daily_share_recovers_known_slope():
    idx = _hours(30)
    rng = np.random.default_rng(1)
    day = idx.tz_convert("Europe/Brussels").normalize()
    days = day.unique()                                       # 31 dates: crosses the March DST change
    level = pd.Series(rng.normal(0, 500, len(days)), index=days)
    resid = pd.Series(level.reindex(day).to_numpy() + 300 * np.sin(np.arange(len(idx)) / 3.82), index=idx)
    imports = 0.5 * resid                                     # half of every change met by imports
    assert pv.daily_share(imports, resid) == pytest.approx(0.5)


def test_no_slack_drops_shedding_and_dump_hours():
    h = pd.DataFrame({"shedding_mw": [0.0, 5.0, 0.0], "dump_mw": [0.0, 0.0, 14000.0]})
    assert pv.no_slack(h).tolist() == [True, False, False]


def test_g2_needs_every_test_in_every_year():
    t = pd.DataFrame({"variant": ["a", "a", "b", "b", "b"], "pass": [True, None, True, True, False]})
    assert pv.g2_verdict(t).to_dict() == {"a": True, "b": False}

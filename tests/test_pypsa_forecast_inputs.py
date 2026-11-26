"""Item 5 forecast inputs: the cutoff rules must never let information after 14:00 Brussels D-1 in."""
import numpy as np
import pandas as pd

from price_signals import pypsa_forecast_inputs as pf


def utc(*ts):
    return pd.DatetimeIndex([pd.Timestamp(t, tz="UTC") for t in ts])


def test_cutoff_is_14h_brussels_on_previous_day_incl_dst():
    # winter: 2022-01-10 05:00 UTC = 06:00 CET on 10 Jan -> cutoff 9 Jan 14:00 CET = 13:00 UTC
    # summer: 2022-07-10 21:30 UTC = 23:30 CEST on 10 Jul -> cutoff 9 Jul 14:00 CEST = 12:00 UTC
    # day after spring-forward (28 Mar 2022, 00:00 CEST = 27 Mar 22:00 UTC): cutoff 27 Mar 14:00 CEST = 12:00 UTC
    c = pf.cutoff(utc("2022-01-10 05:00", "2022-07-10 21:30", "2022-03-27 22:00"))
    assert list(c) == list(utc("2022-01-09 13:00", "2022-07-09 12:00", "2022-03-27 12:00"))


def test_first_delivery_day_before_and_after_cutoff():
    # created 9 Jan 13:59 CET (12:59 UTC) -> known for 10 Jan; 14:01 CET -> only from 11 Jan; exactly 14:00 -> 10 Jan
    t = pd.Series(pd.to_datetime(["2022-01-09 12:59", "2022-01-09 13:01", "2022-01-09 13:00"], utc=True))
    d = pf.first_delivery_day(t)
    assert list(d) == list(utc("2022-01-09 23:00", "2022-01-10 23:00", "2022-01-09 23:00"))


def test_persistence_uses_only_values_before_the_cutoff():
    idx = pd.date_range("2022-01-01 23:00", periods=24 * 5, freq="h", tz="UTC")   # Brussels days 2-6 Jan
    s = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    p, _ = pf.persistence(s, idx)
    cut = pf.cutoff(idx)
    src = idx[np.searchsorted(s.to_numpy(), p.to_numpy())]                       # hour whose value was used
    ok = idx >= idx[0] + pd.Timedelta(hours=48)          # earlier hours have no day before the cutoff (bfill, counted)
    assert (src[ok] < cut[ok]).all()
    # 10:00 CET on 5 Jan (09:00 UTC) -> 4 Jan 10:00 CET (24 h back); 20:00 CET -> 3 Jan 20:00 CET (48 h back)
    assert p[pd.Timestamp("2022-01-05 09:00", tz="UTC")] == s[pd.Timestamp("2022-01-04 09:00", tz="UTC")]
    assert p[pd.Timestamp("2022-01-05 19:00", tz="UTC")] == s[pd.Timestamp("2022-01-03 19:00", tz="UTC")]


def test_latest_run_by_cutoff_ignores_later_runs():
    df = pd.DataFrame({"publishTime": ["2022-01-09T10:00Z", "2022-01-09T12:30Z", "2022-01-09T13:30Z"],
                       "start": ["2022-01-10T05:00Z"] * 3, "v": [1.0, 2.0, 3.0]})
    s = pf.latest_run_by_cutoff(df, "v")            # cutoff for 10 Jan = 9 Jan 13:00 UTC
    assert s.iloc[0] == 2.0


def test_known_segments_planned_known_unplanned_from_next_cutoff():
    o = pd.DataFrame({
        "start": pd.to_datetime(["2022-01-10 00:00", "2022-01-10 00:00"], utc=True),
        "end": pd.to_datetime(["2022-01-20 00:00", "2022-01-20 00:00"], utc=True),
        "lost_mw": [100.0, 200.0],
        "created_doc_time": ["2022-01-12 08:00Z", "2022-01-12 08:00Z"],
        "businesstype": ["Planned maintenance", "Unplanned outage"]})
    s = pf.known_segments(o)
    assert s["start"].iloc[0] == pd.Timestamp("2022-01-10 00:00", tz="UTC")       # planned: known throughout
    assert s["start"].iloc[1] == pd.Timestamp("2022-01-12 23:00", tz="UTC")       # unplanned: from 13 Jan (Brussels)


def test_mos_uses_only_past_and_removes_a_definition_gap():
    """Observed = 2 x forecast + 100 throughout; after 7 days of history the correction recovers it exactly.
    A jump in the observed series on the delivery day itself must not leak into that day's correction."""
    idx = pd.date_range("2022-01-01 23:00", periods=24 * 20, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    fc = pd.Series(rng.uniform(100, 200, len(idx)), index=idx)
    obs = 2 * fc + 100
    last = idx >= idx[-24]
    obs_jump = obs.where(~last, obs + 1000)                       # only the last delivery day changes
    m, n_raw = pf.mos(fc, obs_jump, idx)
    assert n_raw == 8 * 24                     # 7 full days before the 14:00 D-1 cutoff -> from day 9 on
    ok = idx >= idx[0] + pd.Timedelta(days=8)
    np.testing.assert_allclose(m[ok], (2 * fc + 100)[ok], rtol=1e-6)


def test_persistence_mean_averages_known_days_only():
    idx = pd.date_range("2022-01-01 23:00", periods=24 * 12, freq="h", tz="UTC")
    s = pd.Series(np.repeat(np.arange(12, dtype=float), 24), index=idx)   # value = day number
    p, _ = pf.persistence_mean(s, idx, days=3)
    t = idx[24 * 10 + 9]                                           # day 10, 10:00 Brussels: days 9, 8, 7 known
    assert p[t] == 8.0
    t = idx[24 * 10 + 20]                                          # day 10, 21:00 Brussels: days 8, 7, 6
    assert p[t] == 7.0

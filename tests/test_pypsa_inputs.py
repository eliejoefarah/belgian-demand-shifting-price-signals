"""Fast tests for the PyPSA input builder (price_signals.fuel_prices, zone_inputs,
zone_fleets, pypsa_inputs). Synthetic data only: no raw files are read."""
import numpy as np
import pandas as pd
import pytest

from price_signals import fuel_prices as fp
from price_signals import zone_inputs as zi
from price_signals import zone_fleets as zf
from price_signals.pypsa_inputs import (_balance, capped_availability, monthly_broadcast, trailing_daily,
                                       type_availability)


# ---------------------------------------------------------------- time handling
@pytest.mark.parametrize("year", [2022, 2023])
def test_hourly_index_is_brussels_year(year):
    idx = fp.hourly_index(year)
    assert len(idx) == 8760 and str(idx.tz) == "UTC"
    assert idx[0] == pd.Timestamp(f"{year}-01-01 00:00", tz="Europe/Brussels")
    assert (np.diff(zi.epoch_s(idx)) == 3600).all()


def test_gas_day_runs_06_to_06_brussels():
    t = pd.DatetimeIndex(["2022-01-01 05:00", "2022-01-01 06:00", "2022-07-01 05:59", "2022-07-01 06:00"],
                         tz="Europe/Brussels").tz_convert("UTC")
    assert list(fp.gas_day(t).strftime("%Y-%m-%d")) == ["2021-12-31", "2022-01-01", "2022-06-30", "2022-07-01"]


def test_daily_to_hourly_raises_on_missing_day():
    idx = fp.hourly_index(2022)[:24]          # gas days 31 Dec and 1 Jan
    daily = pd.Series(1.0, index=pd.date_range("2021-12-31", "2022-01-01"))
    assert fp.daily_to_hourly(daily, idx, True, "x").iloc[0] == 1.0
    with pytest.raises(ValueError):
        fp.daily_to_hourly(daily.iloc[:1], idx, False, "x")


def test_step_daily_holds_and_backfills():
    pts = pd.Series([10.0, 20.0], index=pd.to_datetime(["2022-01-10", "2022-01-12"]))
    s = fp.step_daily(pts, "2022-01-08", "2022-01-13", backfill_days=31)
    assert s.tolist() == [10.0, 10.0, 10.0, 10.0, 20.0, 20.0]
    assert fp.step_daily(pts, "2022-01-08", "2022-01-13").isna().sum() == 2


def test_settlement_period_to_utc_on_clock_change_days():
    # 27 Mar 2022 (spring forward, 46 periods) and 30 Oct 2022 (fall back, 50 periods)
    t = zi.settlement_to_utc(pd.to_datetime(["2022-03-27"] * 2 + ["2022-10-30"] * 2), [1, 46, 1, 50])
    assert list(t.strftime("%Y-%m-%d %H:%M")) == ["2022-03-27 00:00", "2022-03-27 22:30",
                                                  "2022-10-29 23:00", "2022-10-30 23:30"]


def test_neso_dates_both_formats():
    d = zi._neso_dates(pd.Series(["01-JAN-2022", "01-Apr-23", "31-Dec-23"]))
    assert list(d.dt.strftime("%Y-%m-%d")) == ["2022-01-01", "2023-04-01", "2023-12-31"]


# ---------------------------------------------------------------- gaps and outages
def test_fill_short_gaps_only_fills_short_runs():
    s = pd.Series(np.arange(30, dtype=float))
    s[2:5] = np.nan        # 3 h
    s[10:17] = np.nan      # 7 h
    f, n = zi.fill_short_gaps(s, max_gap_h=6)
    assert n == 3 and f[2:5].tolist() == [2.0, 3.0, 4.0] and f[10:17].isna().all()


def test_segment_hourly_mean_matches_brute_force():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2022-01-01", periods=48, freq="1h", tz="UTC")
    t0 = zi.epoch_s(idx)[0]
    s = t0 - 7200 + rng.integers(0, 52 * 3600, 200)
    e = s + rng.integers(0, 10 * 3600, 200)
    v = rng.uniform(0, 100, 200)
    got = zi.segment_hourly_mean(s, e, v, idx)
    brute = np.zeros(48)
    for k in range(48):
        a, b = t0 + 3600 * k, t0 + 3600 * (k + 1)
        brute[k] = (v * np.clip(np.minimum(b, e) - np.maximum(a, s), 0, 3600)).sum() / 3600
    np.testing.assert_allclose(got, brute, rtol=1e-9, atol=1e-6)


def test_lost_mw_by_type_with_datetime_columns():
    idx = pd.date_range("2022-01-01", periods=4, freq="1h", tz="UTC")
    seg = pd.DataFrame({"plant_type": ["Fossil Gas", "Nuclear"],
                        "start": pd.to_datetime(["2022-01-01 00:30", "2022-01-01 01:00"], utc=True),
                        "end": pd.to_datetime(["2022-01-01 02:00", "2022-01-01 03:00"], utc=True),
                        "lost_mw": [100.0, 50.0]})
    lost = zi.lost_mw_by(seg, "plant_type", idx)
    assert lost["Fossil Gas"].tolist() == [50.0, 100.0, 0.0, 0.0]
    assert lost["Nuclear"].tolist() == [0.0, 50.0, 50.0, 0.0]


def test_gb_remit_segments_use_profile_when_present():
    notices = pd.DataFrame([
        {"affectedUnit": "U1", "fuelType": "Fossil Gas", "normalCapacity": 500.0, "availableCapacity": 200.0,
         "eventStartTime": "2022-01-01T00:00Z", "eventEndTime": "2022-01-01T02:00Z", "outageProfile": None},
        {"affectedUnit": "U2", "fuelType": "Nuclear", "normalCapacity": 600.0, "availableCapacity": 0.0,
         "eventStartTime": "2022-01-01T00:00Z", "eventEndTime": "2022-01-01T02:00Z",
         "outageProfile": [{"startTime": "2022-01-01T00:00Z", "endTime": "2022-01-01T01:00Z", "capacity": 600.0},
                           {"startTime": "2022-01-01T01:00Z", "endTime": "2022-01-01T02:00Z", "capacity": 100.0}]}])
    s = zi.gb_remit_segments(notices)
    assert s["lost_mw"].tolist() == [300.0, 0.0, 500.0]


def test_gb_units_keep_units_with_a_notice_in_the_year():
    n = pd.DataFrame({"affectedUnit": ["A", "A", "B", "C"], "fuelType": ["Fossil Gas"] * 3 + ["Nuclear"],
                      "normalCapacity": [400.0, 420.0, 300.0, 1000.0],
                      "eventStartTime": ["2022-03-01T00:00Z", "2023-02-01T00:00Z", "2021-01-01T00:00Z", "2021-12-30T00:00Z"],
                      "eventEndTime": ["2022-03-02T00:00Z", "2023-02-02T00:00Z", "2021-02-01T00:00Z", "2022-01-05T00:00Z"]})
    u = zi.gb_units(n, 2022).set_index("unit")
    assert set(u.index) == {"A", "C"} and u.loc["A", "capacity_mw"] == 400.0


# ---------------------------------------------------------------- availability, floor, balance
def test_type_availability_caps_and_floors():
    idx = pd.RangeIndex(4)
    obs = pd.Series([100.0, 300.0, 50.0, 0.0], index=idx)
    lost = pd.Series([0.0, 200.0, 400.0, 0.0], index=idx)
    avail, n = type_availability(250.0, lost, obs)    # cap_eff = max(250, 300) = 300
    assert avail.tolist() == [300.0, 300.0, 50.0, 300.0]
    assert n == 2                                        # hours 1 and 2: observed above cap - lost


def test_monthly_broadcast_min():
    idx = pd.date_range("2022-01-31 20:00", periods=8, freq="1h", tz="UTC")   # crosses into Feb (Brussels)
    s = pd.Series([5.0, 4, 3, 2, 9, 8, 7, 6], index=idx)
    m = monthly_broadcast(s, "min")
    assert m.tolist() == [3.0] * 3 + [2.0] * 5          # 23:00 UTC = 00:00 Brussels 1 Feb


def _hours(days, start="2022-03-01 00:00"):
    return pd.date_range(pd.Timestamp(start, tz="Europe/Brussels").tz_convert("UTC"), periods=24 * days,
                         freq="1h")


def test_trailing_daily_window_ends_at_1400_d_minus_1():
    idx = _hours(10)
    s = pd.Series(np.arange(len(idx), dtype=float), index=idx)       # increasing: max = last hour in window
    mx = trailing_daily(s, "max", 7)
    local = idx.tz_convert("Europe/Brussels")
    d = local.normalize()[24 * 9]                                   # day 10 (9 Mar)
    expect = float(s[local < d - pd.Timedelta(hours=10)].iloc[-1])  # last hour before 14:00 on 8 Mar = 13:00
    assert mx[local.normalize() == d].eq(expect).all()
    mn = trailing_daily(s, "min", 2)                                # window 6 Mar 14:00 - 8 Mar 14:00
    assert mn[local.normalize() == d].eq(float(s[local == d - pd.Timedelta(hours=58)].iloc[0])).all()


def test_trailing_daily_is_causal():
    idx = _hours(10)
    rng = np.random.default_rng(0)
    s = pd.Series(rng.random(len(idx)), index=idx)
    local = idx.tz_convert("Europe/Brussels")
    cut = local.normalize()[24 * 6] - pd.Timedelta(hours=10)       # 14:00 on day 6 (D-1 of day 7)
    s2 = s.copy()
    s2[local >= cut] = 1e9                                          # change everything from the cutoff on
    for how in ("max", "min"):
        a, b = trailing_daily(s, how, 7), trailing_daily(s2, how, 7)
        day7 = local.normalize() == local.normalize()[24 * 6]
        assert a[day7].equals(b[day7])


def test_trailing_daily_edge_rule_and_history():
    idx = _hours(3, "2023-01-01 00:00")
    s = pd.Series(5.0, index=idx)
    out = trailing_daily(s, "max", 7)
    local = idx.tz_convert("Europe/Brussels")
    assert out[local.day == 1].isna().all()                         # no history before 1 Jan
    assert out[local.day == 2].isna().all()                         # 14 h < 24 h minimum
    assert out[local.day == 3].eq(5.0).all()                        # 38 h of history
    hist = pd.Series(9.0, index=_hours(10, "2022-12-22 00:00"))
    withh = trailing_daily(s, "max", 7, history=hist)
    assert withh[local.day == 1].eq(9.0).all()                      # previous year fills day 1


def test_cap_adds_announced_returns():
    idx = _hours(10)
    local = idx.tz_convert("Europe/Brussels")
    obs = pd.Series(1000.0, index=idx)                       # a 1,300 MW unit was out all along ...
    announced = pd.Series(1000.0, index=idx)
    back = local >= local.normalize()[24 * 9]                # ... and is announced back on day 10
    announced[back] = 2300.0
    avail = np.maximum(announced, obs)
    capped, ret = capped_availability(avail, announced, obs)
    day9, day10 = local.normalize() == local.normalize()[24 * 8], back
    assert capped[day9].eq(1000.0).all() and ret[day9].eq(0.0).all()
    assert capped[day10].eq(2300.0).all() and ret[day10].eq(1300.0).all()   # 1,000 shown + 1,300 back
    assert capped[local.day == 1].eq(avail[local.day == 1]).all()            # no history: no cap
    day8 = local.normalize() == local.normalize()[24 * 7]   # window 28 Feb 14:00 - 7 Mar 14:00 holds only
    assert capped[day8].eq(avail[day8]).all()                # 158 observed h < full 168 h -> no cap


def test_balance_identity():
    i = pd.RangeIndex(3)
    load, fixed = pd.Series([100.0, 90, 80], i), pd.Series([30.0, 20, 10], i)
    disp, mod, bnd = pd.Series([50.0, 40, 60], i), pd.Series([15.0, 25, 5], i), pd.Series([10.0, 0, -5], i)
    b = _balance(load, fixed, disp, mod, bnd, fixed * 0.5)
    np.testing.assert_allclose(b["net_load"], disp + mod)
    np.testing.assert_allclose(b["residual"], [5.0, -5.0, -10.0])


# ---------------------------------------------------------------- tranches and costs
def test_diw_eta_table_values():
    assert zf.diw_eta("ccgt", 2010) == pytest.approx(0.60)
    assert zf.diw_eta("ccgt", 1995) == pytest.approx(0.50)
    assert zf.diw_eta("lignite", 2030) == pytest.approx(0.47)     # held flat after 2010
    assert zf.diw_eta("nuclear", 1975) == pytest.approx(0.33)


def test_tranches_merge_small_tech_and_bins():
    u = pd.DataFrame({"Technology": ["CCGT", "CCGT", "CCGT", "OCGT", "Steam Turbine", None],
                      "Capacity": [400.0, 400.0, 30.0, 20.0, 140.0, 10.0],
                      "DateIn": [2001, 2012, 1975, 1990, 1972, np.nan]})
    tr = zf.tranches_for_type(u, "gas")
    assert tr["share"].sum() == pytest.approx(1.0)
    assert set(tr["tech"]) == {"ccgt", "steam"}                   # OCGT (2 %) merged into CCGT
    assert (tr["share"] >= zf.MIN_SHARE - 1e-12).all()
    assert len(tr) == 3                                            # ccgt 2000s(+), ccgt >=2010, steam


def test_marginal_cost_by_hand_with_cps():
    idx = pd.RangeIndex(1)
    prices = pd.DataFrame({"gas_GB": [36.0], "gas_NL": [36.0], "co2_eu": [80.0], "co2_gb": [60.0],
                           "cps_gas": [4.0]}, index=idx)
    tr = pd.DataFrame({"id": ["NL|g", "GB|g"], "zone": ["NL", "GB"], "fuel": ["gas", "gas"], "eta": [0.5, 0.5],
                       "ef_t_per_mwh_el": [0.4, 0.4], "vom": [3.5, 3.5]})
    c = zf.marginal_cost(tr, prices)
    assert c["NL|g"].iloc[0] == pytest.approx(36 / 0.5 + 80 * 0.4 + 3.5)
    assert c["GB|g"].iloc[0] == pytest.approx(36 / 0.5 + 60 * 0.4 + 4 / 0.5 + 3.5)


def test_cps_per_fuel_close_to_18_gbp_per_t():
    cps = fp.cps_gbp_per_mwh_th()
    for fuel in ("gas", "hard_coal"):
        assert cps[fuel] == pytest.approx(18 * fp.IPCC_T_CO2_PER_MWH[fuel], rel=0.05)


def test_unit_conversions():
    assert fp.COAL_MWH_PER_T == pytest.approx(6.978, abs=1e-3)
    assert fp.OIL_MWH_PER_BBL == pytest.approx(1.603, abs=1e-3)
    assert fp.IPCC_T_CO2_PER_MWH["gas"] == pytest.approx(0.20196)


# ---------------------------------------------------------------- BE ZTP delivery mapping
def test_ztp_spread_delivery_day_convention():
    em = pd.DataFrame({
        "date": pd.to_datetime(["2022-06-03"] * 2 + ["2022-12-16"] * 4),
        "commodity_type": [fp.DA, fp.DA, fp.DA, fp.DA, fp.WE, fp.WE],
        "hub_name": ["ZTP", "TTF"] * 3,
        "last_price": [90.0, 100.0, 80.0, 85.0, 70.0, 78.0]})
    sp = fp._ztp_spread_by_delivery(em)
    assert sp[pd.Timestamp("2022-06-03")] == -10.0                 # before the switch: date = delivery
    assert sp[pd.Timestamp("2022-12-19")] == -5.0                  # Fri trading -> Mon delivery
    assert sp[pd.Timestamp("2022-12-17")] == -8.0 and sp[pd.Timestamp("2022-12-18")] == -8.0

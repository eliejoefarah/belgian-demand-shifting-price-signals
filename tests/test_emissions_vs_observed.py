"""price_signals.emissions_vs_observed: arithmetic of the comparison table (item 4)."""
import numpy as np
import pandas as pd
import pytest

from price_signals import emissions_vs_observed as ev


def test_row_diff_and_error():
    r = ev.row("c", 2023, "m", "BE", "gas", "year", "co2_mt", 4.4, "ref", 4.0)
    assert r["diff"] == pytest.approx(0.4)
    assert r["err_pct"] == pytest.approx(10.0)
    assert np.isnan(ev.row("c", 2023, "m", "GB", "oil", "year", "co2_mt", 0.1, "ref", 0.0)["err_pct"])


def test_by_period_uses_brussels_months_and_year_total():
    # 2022-12-31 23:00 UTC is 1 Jan 00:00 in Brussels -> January of 2023, not December 2022
    idx = pd.date_range("2022-12-31 23:00", "2023-12-31 22:00", freq="h", tz="UTC")
    h = pd.DataFrame({"BE|gas": 1.0}, index=idx)
    m = ev.by_period(h, 1.0, 2023)
    assert list(m.index[:2]) == ["2023-01", "2023-02"]
    assert m.at["2023-01", "BE|gas"] == 31 * 24
    assert m.at["year", "BE|gas"] == len(idx)
    assert m.drop("year")["BE|gas"].sum() == len(idx)


def test_zone_totals():
    df = pd.DataFrame({"FR|gas": [1.0], "FR|oil": [2.0], "NL|gas": [5.0]})
    out = ev.with_zone_totals(df)
    assert out.at[0, "FR|all_fuels"] == 3.0 and out.at[0, "NL|all_fuels"] == 5.0


def test_be_merit_ets_fills_blank_unit_with_other_year_rate():
    u = pd.read_csv(ev.Path(ev.__file__).with_name("be_units.csv"))
    u = u[u["role"] == "merit"]
    total, label = ev.be_merit_ets(2023)
    m = u[u["unit"].str.startswith("Marcinelle")].iloc[0]
    fill = m["gen_mwh_2023"] * m["ets_t_2022"] / m["gen_mwh_2022"]
    assert total == pytest.approx((u["ets_t_2023"].sum() + fill) / 1e6)
    assert "Marcinelle" in label
    total22, label22 = ev.be_merit_ets(2022)
    assert total22 == pytest.approx(u["ets_t_2022"].sum() / 1e6) and label22 == "ETS of the 10 merit units"


def test_cancellation_levels_expose_cancelling_errors():
    """+1 t/h gas and -1 t/h coal: net 0, per-fuel 2x; a gas error that flips sign each hour: hidden until per hour."""
    idx = pd.date_range("2022-12-31 23:00", periods=48, freq="h", tz="UTC")
    obs = pd.DataFrame({"DE_LU|gas": 10.0, "DE_LU|hard_coal": 10.0}, index=idx)
    flip = np.where(np.arange(48) % 2 == 0, 1.0, -1.0)
    mod = pd.DataFrame({"DE_LU|gas": 11.0 + flip, "DE_LU|hard_coal": 9.0}, index=idx)
    c = ev.cancellation(2023, ((obs, obs), {"m": (mod, mod)}))
    v = c[c["zone"] == "DE_LU"].set_index("level")["error_mt"] * 1e6
    assert v["net_year"] == pytest.approx(0.0)
    assert v["fuel_year"] == pytest.approx(2 * 48)
    assert v["fuel_month"] == pytest.approx(2 * 48)
    assert v["fuel_hour"] == pytest.approx(48 * 1 + 24 * 2 + 24 * 0)   # coal 1/h; gas |1+1| or |1-1|
    assert list(v[list(ev.LEVELS)]) == sorted(v[list(ev.LEVELS)])

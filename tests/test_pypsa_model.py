"""Hand-checkable tests of the 5-zone PyPSA model (price_signals.pypsa_model).

Synthetic inputs: every zone exists (the model always builds all 5), but only BE and FR
have demand / plants; all other links have zero capacity. Expected values worked out by
hand from the merit order; the noise (0.009-0.011 EUR/MWh) never changes an order here.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pypsa")
from price_signals import pypsa_model as pm  # noqa: E402

H = pd.date_range("2022-06-01 10:00", periods=2, freq="1h", tz="UTC")


def make_inputs(be_demand, be_ren=0.0, be_gas=500.0, fr_nuc=1000.0, link=200.0, floor_gas=0.0,
                fr_demand=0.0):
    z = pm.ZONES
    zeros = pd.DataFrame(0.0, index=H, columns=list(z))
    demand = zeros.copy()
    demand["BE"], demand["FR"] = be_demand, fr_demand
    ren = zeros.copy()
    ren["BE"] = be_ren
    tr = pd.DataFrame({"id": ["BE|gas", "FR|nuclear"], "zone": ["BE", "FR"], "fuel": ["gas", "nuclear"],
                       "ef_t_per_mwh_el": [0.37, 0.0]})
    p_max = pd.DataFrame({"BE|gas": be_gas, "FR|nuclear": fr_nuc}, index=H)
    p_min = pd.DataFrame({"BE|gas": floor_gas, "FR|nuclear": 0.0}, index=H)
    cost = pd.DataFrame({"BE|gas": 80.0, "FR|nuclear": 10.0}, index=H)
    names = [f"{a}->{b}" for a, b in pm.BORDERS] + [f"{b}->{a}" for a, b in pm.BORDERS]
    cap = pd.DataFrame(0.0, index=H, columns=names)
    cap["BE->FR"] = cap["FR->BE"] = link
    flows = pd.DataFrame(0.0, index=H, columns=names)
    return {"demand": demand, "renewables": ren, "tranches": tr, "p_max": p_max, "p_min": p_min,
            "cost": cost, "link_cap": cap, "flows": flows}


def run(inp, **kw):
    return pm.run_year(2022, inp=inp, months=[H], **kw).hourly


def test_cheap_import_responds():
    h = run(make_inputs(be_demand=100.0))
    assert h["mef_g_per_kwh"].tolist() == pytest.approx([0.0, 0.0], abs=1e-6)
    assert (h["marginal_zone"] == "FR").all()
    assert h["flow_BE-FR"].tolist() == pytest.approx([-100.0, -100.0], abs=1e-6)   # FR -> BE


def test_congested_link_makes_domestic_gas_marginal():
    h = run(make_inputs(be_demand=300.0))
    assert h["mef_g_per_kwh"].tolist() == pytest.approx([370.0, 370.0], rel=1e-6)
    assert (h["marginal_zone"] == "BE").all()
    assert h["price_BE"].iloc[0] == pytest.approx(80.0, abs=0.05)


def test_surplus_curtails_renewables_and_mef_is_zero():
    h = run(make_inputs(be_demand=300.0, be_ren=500.0, link=0.0))
    assert h["curtailed_mw_BE"].tolist() == pytest.approx([200.0, 200.0], abs=1e-6)
    assert h["mef_g_per_kwh"].tolist() == pytest.approx([0.0, 0.0], abs=1e-6)


def test_shortage_gives_nan_mef():
    h = run(make_inputs(be_demand=1000.0))          # 500 gas + 200 import < 1000
    assert h["shedding_mw"].tolist() == pytest.approx([300.0, 300.0], abs=1e-6)
    assert h["mef_g_per_kwh"].isna().all()


def test_floor_forces_gas_and_import_serves_the_margin():
    r = pm.run_year(2022, inp=make_inputs(be_demand=100.0, floor_gas=50.0), months=[H])
    assert r.dispatch["BE|gas"].tolist() == pytest.approx([50.0, 50.0], abs=1e-6)
    assert r.hourly["mef_g_per_kwh"].tolist() == pytest.approx([0.0, 0.0], abs=1e-6)
    r2 = pm.run_year(2022, inp=make_inputs(be_demand=100.0, floor_gas=50.0), months=[H], floor=False)
    assert r2.dispatch["BE|gas"].tolist() == pytest.approx([0.0, 0.0], abs=1e-6)


def test_fixed_links_reproduce_observed_flows():
    inp = make_inputs(be_demand=100.0)
    inp["flows"]["FR->BE"] = 40.0
    h = run(inp, fix_links=True)
    assert h["flow_BE-FR"].tolist() == pytest.approx([-40.0, -40.0], abs=1e-6)
    assert h["mef_g_per_kwh"].tolist() == pytest.approx([370.0, 370.0], rel=1e-6)   # imports frozen


def test_noise_is_pypsa_eur_range_and_subset_independent():
    full = pm._noise(["a", "b", "c"])
    assert ((full >= 0.009) & (full <= 0.011)).all()
    assert pm._noise(["a", "b", "c"]).equals(full)


def test_link_capacity_quantile_and_max():
    idx = pd.date_range("2022-01-01", periods=48, freq="1h", tz="UTC")
    f = pd.DataFrame({"A->B": np.arange(48.0)}, index=idx)
    assert pm.link_capacity(f, "max")["A->B"].eq(47.0).all()
    assert pm.link_capacity(f, 0.5)["A->B"].iloc[0] == pytest.approx(f["A->B"].quantile(0.5))


def test_soft_cap_is_last_resort_before_shedding():
    # BE demand 700: gas capped at 300 (+300 above cap), FR import 200 -> 200 MW above the cap
    inp = make_inputs(be_demand=700.0, be_gas=300.0)
    inp["p_above"] = pd.DataFrame({"BE|gas": 300.0, "FR|nuclear": 0.0}, index=H)
    r = pm.run_year(2022, inp=inp, months=[H])
    h = r.hourly
    assert h["shedding_mw"].tolist() == pytest.approx([0.0, 0.0], abs=1e-6)
    assert h["above_cap_mw"].tolist() == pytest.approx([200.0, 200.0], abs=1e-6)
    assert h["mef_g_per_kwh"].tolist() == pytest.approx([370.0, 370.0], rel=1e-6)   # above-cap gas responds
    assert h["price_BE"].iloc[0] == pytest.approx(80.0 + 80.0, abs=0.05)            # own cost + hourly top cost
    h2 = run(make_inputs(be_demand=700.0, be_gas=300.0))                              # hard cap: shedding
    assert h2["shedding_mw"].tolist() == pytest.approx([200.0, 200.0], abs=1e-6)


def test_soft_cap_unused_while_regular_capacity_remains():
    inp = make_inputs(be_demand=300.0)                       # 500 gas below the cap, enough
    inp["p_above"] = pd.DataFrame({"BE|gas": 300.0, "FR|nuclear": 0.0}, index=H)
    h = pm.run_year(2022, inp=inp, months=[H]).hourly
    assert h["above_cap_mw"].tolist() == pytest.approx([0.0, 0.0], abs=1e-6)
    assert h["price_BE"].iloc[0] == pytest.approx(80.0, abs=0.05)

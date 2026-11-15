"""PyPSA WP0 (PLAN.md Phase 3 option (c)): install check on a tiny 2-zone network.

Zone A ("BE"-like) has a cheap low-carbon unit, zone B a cheap gas unit and an
expensive peaker; one line links them. Every expected number is worked out by
hand in the docstrings, so the test checks PyPSA + HiGHS, not our own code.
"""

import pypsa
import pytest

CHEAP_A = dict(cost=10.0, g=0.0)      # EUR/MWh, tCO2/MWh_el (nuclear-like)
GAS_B = dict(cost=60.0, g=0.37)       # CCGT-like
PEAK_B = dict(cost=120.0, g=0.60)     # open-cycle-like


def build(line_mw, load_a=100.0, load_b=150.0):
    n = pypsa.Network()
    n.set_snapshots([0])
    n.add("Carrier", "nuclear", co2_emissions=CHEAP_A["g"])
    n.add("Carrier", "ccgt", co2_emissions=GAS_B["g"])
    n.add("Carrier", "ocgt", co2_emissions=PEAK_B["g"])
    for bus in ("A", "B"):
        n.add("Bus", bus, carrier="AC")
    n.add("Generator", "A_nuc", bus="A", carrier="nuclear", p_nom=200,
          marginal_cost=CHEAP_A["cost"])
    n.add("Generator", "B_ccgt", bus="B", carrier="ccgt", p_nom=100,
          marginal_cost=GAS_B["cost"])
    n.add("Generator", "B_ocgt", bus="B", carrier="ocgt", p_nom=100,
          marginal_cost=PEAK_B["cost"])
    n.add("Link", "A-B", bus0="A", bus1="B", p_nom=line_mw, p_min_pu=-1,
          efficiency=1.0)
    n.add("Load", "A_load", bus="A", p_set=load_a)
    n.add("Load", "B_load", bus="B", p_set=load_b)
    status, cond = n.optimize(solver_name="highs", log_to_console=False,
                              include_objective_constant=False)
    assert (status, cond) == ("ok", "optimal")
    return n


def emissions_t(n):
    g = n.generators_t.p.iloc[0]
    rate = n.generators.carrier.map(n.carriers.co2_emissions)
    return float((g * rate).sum())


def test_line_binding_prices_and_dispatch():
    """Line 50 MW: A runs 100 + 50 export = 150 MW of nuclear (below its 200 MW
    cap, so A's price = 10). B needs 150 - 50 = 100 MW: CCGT at its 100 MW cap,
    peaker 0, so B's price is anywhere in [60, 120] (degenerate) -> only checked
    to be in that range. Flow A->B = 50 (binding)."""
    n = build(line_mw=50)
    p = n.generators_t.p.iloc[0]
    assert p["A_nuc"] == pytest.approx(150)
    assert p["B_ccgt"] == pytest.approx(100)
    assert p["B_ocgt"] == pytest.approx(0, abs=1e-6)
    assert n.links_t.p0.iloc[0]["A-B"] == pytest.approx(50)
    price = n.buses_t.marginal_price.iloc[0]
    assert price["A"] == pytest.approx(10)
    assert 60 - 1e-6 <= price["B"] <= 120 + 1e-6


def test_mef_by_perturbation_binding_vs_slack_line():
    """MEF of +1 MW in B, the PLAN WP4 'mef_by_perturbation' idea:
    - line 50 MW (binding), B load 160: CCGT at cap, peaker 10 -> +1 MW is
      met by the peaker -> MEF = 0.60 t/MWh, price B = 120.
    - line 200 MW (slack): all of B's import comes from A's nuclear until its
      200 MW cap; A load 50, B load 100 -> nuclear 150, +1 MW met by nuclear
      via the line -> MEF = 0 (an import response), price A = B = 10."""
    base = build(line_mw=50, load_b=160)
    up = build(line_mw=50, load_b=161)
    assert emissions_t(up) - emissions_t(base) == pytest.approx(0.60)
    assert base.buses_t.marginal_price.iloc[0]["B"] == pytest.approx(120)

    base = build(line_mw=200, load_a=50, load_b=100)
    up = build(line_mw=200, load_a=50, load_b=101)
    assert emissions_t(up) - emissions_t(base) == pytest.approx(0, abs=1e-9)
    assert up.links_t.p0.iloc[0]["A-B"] == pytest.approx(101)
    price = base.buses_t.marginal_price.iloc[0]
    assert price["A"] == pytest.approx(10) and price["B"] == pytest.approx(10)

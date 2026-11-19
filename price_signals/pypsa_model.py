"""
5-zone hourly economic dispatch with PyPSA and the marginal emission factor (MEF) by
perturbation (PLAN.md Phase 3 option (c), WP4; design temp_phase3_log.md 5.86-5.87).

Network (one bus per zone: BE, FR, NL, DE_LU, GB):
- Demand per bus = net_load + fixed_renewable (from data/pypsa_inputs/{year}/balance.csv):
  everything the zone needs from its renewables, dispatchable tranches and modelled links.
  Non-renewable fixed output (BE nuclear, biomass, waste, steel-works gas, NL "Other", ...)
  and the boundary exchanges are netted into it (held at observed).
- Renewables: one generator per bus, p_max = observed wind + solar + run-of-river, p_min 0,
  cost 0 -> curtailed only in surplus hours (as PyPSA-Eur; Ben Amor et al. 2025 p. 2: in
  curtailment hours an extra MWh causes no CO2).
- Dispatchable tranches: hourly p_max (availability), optional p_min (must-run floor,
  switch), hourly marginal cost; CO2 = p x ef (t/MWh_el).
- Soft cap (p_max "cap7d_soft", 5.91; the default since 5.93, "main" = uncapped sensitivity): each tranche is split into the part below the
  trailing cap and the part above it (up to the announced availability). The part above
  is a last resort: cost = own cost + the highest regular tranche cost in the system that
  hour, so it runs only after every regular tranche in reach and before any load
  shedding; among themselves the above-cap parts keep their own merit order.
- Links: one bidirectional link per modelled border, no losses, hourly limits per
  direction (p99 of observed flow per month by default).
- Load shedding and dump: one generator each per bus at 100,000 EUR/MWh (PyPSA-Eur
  `load_shedding` / `load_sinks` default cost), used only if nothing else balances.
- Ties: PyPSA-Eur `noisy_costs`: 0.01 +/- 0.001 EUR/MWh uniform noise per generator
  (seed 123), drawn once per generator name so it is identical across months and runs.
  Not added to links (deviation from PyPSA-Eur): on bidirectional links a marginal cost
  rewards reverse flow and can drive circular flows around the 5-zone loop.

Hours are independent (no storage, ramping or unit commitment), so each Brussels month is
one LP (HiGHS) and the result equals a full-year solve.

MEF_t = (CO2 of all 5 zones with BE demand + delta_mw - base CO2) / delta_mw, in g/kWh.
NaN when load shedding or the dump changes between the two runs (no plant responds:
definition, as option (a)'s shortage hours; user 17 Nov). Outputs also give the response by zone and fuel.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data" / "pypsa_inputs"
TZ = "Europe/Brussels"
ZONES = ("BE", "FR", "NL", "DE_LU", "GB")
BORDERS = (("BE", "FR"), ("BE", "NL"), ("BE", "DE_LU"), ("BE", "GB"),
           ("FR", "DE_LU"), ("FR", "GB"), ("NL", "DE_LU"), ("NL", "GB"))
SLACK_COST = 100_000.0     # PyPSA-Eur load_shedding / load_sinks default_cost
SLACK_P_NOM = 1e6
NOISE_SEED = 123           # PyPSA-Eur solving.options.seed
SHED_TOL_MW = 1e-3
ABOVE = "|above_cap"       # suffix of the soft-cap last-resort generators


# ---------------------------------------------------------------- inputs
def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def link_capacity(flows: pd.DataFrame, q: float | str) -> pd.DataFrame:
    """Per direction: quantile q of the hourly flow per Brussels month, or "max" (yearly)."""
    if q == "max":
        return pd.DataFrame({c: np.full(len(flows), flows[c].max()) for c in flows}, index=flows.index)
    m = flows.index.tz_convert(TZ).tz_localize(None).to_period("M")
    return flows.groupby(m).transform(lambda s: s.quantile(q))


def load_inputs(year: int, cost: str = "main", p_max: str = "cap7d_soft", link_q: float | str = 0.99) -> dict:
    """Read data/pypsa_inputs/{year}/ into the dict build_network expects.
    cost: main | be_ttf | uka_ccm; p_max: main | nl_other_gas | cap7d | cap7d_soft;
    link_q: 0.99 | 0.95 | "max"."""
    d = INPUTS / str(year)
    bal = _read(d / "balance.csv")
    tr = pd.read_csv(d / "tranches.csv")
    pmax = _read(d / ("p_max.csv" if p_max == "main" else f"p_max_{p_max.removesuffix('_soft')}.csv"))
    pmin = _read(d / "p_min_floor.csv")
    cst = _read(d / f"cost_{cost}.csv")
    flows = _read(d / "flows_observed.csv")
    cap = _read(d / "link_p_max.csv") if link_q == 0.99 else link_capacity(flows, link_q)
    demand = pd.DataFrame({z: bal[f"{z}|net_load"] + bal[f"{z}|fixed_renewable"] for z in ZONES})
    ren = pd.DataFrame({z: bal[f"{z}|fixed_renewable"] for z in ZONES})
    out = {"demand": demand, "renewables": ren, "tranches": tr, "p_max": pmax[tr["id"]],
           "p_min": pmin[tr["id"]], "cost": cst[tr["id"]], "link_cap": cap, "flows": flows}
    if p_max == "cap7d_soft":
        main = _read(d / "p_max.csv")[tr["id"]]
        out["p_above"] = (main - out["p_max"]).clip(lower=0)
    return out


# ---------------------------------------------------------------- network
def _noise(names) -> pd.Series:
    """PyPSA-Eur noisy_costs: 1e-2 + 2e-3 (U - 0.5), one draw per name, independent of
    which subset of components is built (seeded by the sorted name list)."""
    names = sorted(names)
    rng = np.random.default_rng(NOISE_SEED)
    return pd.Series(1e-2 + 2e-3 * (rng.random(len(names)) - 0.5), index=names)


def build_network(inp: dict, hours: pd.DatetimeIndex, extra_be_mw: float = 0.0, floor: bool = True,
                  fix_links: bool = False):
    """PyPSA network for `hours` (tz-aware UTC). PyPSA needs naive snapshots, so the
    network runs on naive UTC timestamps; _extract maps results back to `hours`."""
    import pypsa
    snap = pd.DatetimeIndex(hours).tz_convert("UTC").tz_localize(None)

    def S(x) -> pd.Series:
        return pd.Series(np.asarray(x, dtype=float), index=snap)

    n = pypsa.Network()
    n.set_snapshots(snap)
    tr = inp["tranches"]
    # declare every carrier (labels only; avoids PyPSA's "undefined carriers" warning)
    n.add("Carrier", sorted({"AC", "renewables", "load", "interconnector", *tr["fuel"].unique()}))
    ren_names = [f"{z} renewables" for z in ZONES]
    noise = _noise(list(tr["id"]) + ren_names)
    for z in ZONES:
        n.add("Bus", z, carrier="AC")
        dem = inp["demand"].loc[hours, z] + (extra_be_mw if z == "BE" else 0.0)
        n.add("Load", f"{z} demand", bus=z, p_set=S(dem))
        r = inp["renewables"].loc[hours, z].clip(lower=0)
        pn = max(float(r.max()), 1.0)
        n.add("Generator", f"{z} renewables", bus=z, carrier="renewables", p_nom=pn,
              p_max_pu=S(r / pn), p_min_pu=0.0,
              marginal_cost=S(np.full(len(snap), noise[f"{z} renewables"])))
        n.add("Generator", f"{z} shedding", bus=z, carrier="load", p_nom=SLACK_P_NOM, marginal_cost=SLACK_COST)
        n.add("Generator", f"{z} dump", bus=z, carrier="load", p_nom=SLACK_P_NOM, p_min_pu=-1.0,
              p_max_pu=0.0, marginal_cost=-SLACK_COST)
    for r in tr.itertuples(index=False):
        pmx = inp["p_max"].loc[hours, r.id].clip(lower=0)
        pn = float(pmx.max())
        if pn <= 0:
            continue
        pmin = S(inp["p_min"].loc[hours, r.id].clip(lower=0).clip(upper=pmx) / pn) if floor else 0.0
        n.add("Generator", r.id, bus=r.zone, carrier=r.fuel, p_nom=pn, p_max_pu=S(pmx / pn), p_min_pu=pmin,
              marginal_cost=S(inp["cost"].loc[hours, r.id] + noise[r.id]))
    if "p_above" in inp:
        top = inp["cost"].loc[hours].max(axis=1)          # highest regular tranche cost per hour
        for r in tr.itertuples(index=False):
            pa = inp["p_above"].loc[hours, r.id].clip(lower=0)
            pn = float(pa.max())
            if pn <= 0:
                continue
            n.add("Generator", r.id + ABOVE, bus=r.zone, carrier=r.fuel, p_nom=pn, p_max_pu=S(pa / pn),
                  p_min_pu=0.0, marginal_cost=S(inp["cost"].loc[hours, r.id] + top + noise[r.id]))
    for a, b in BORDERS:
        fwd, bwd = f"{a}->{b}", f"{b}->{a}"
        if fix_links:
            net = (inp["flows"].loc[hours, fwd] - inp["flows"].loc[hours, bwd])
            pn = max(float(net.abs().max()), 1.0)
            pmax = pmin = S(net / pn)
        else:
            cf, cb = inp["link_cap"].loc[hours, fwd], inp["link_cap"].loc[hours, bwd]
            pn = max(float(cf.max()), float(cb.max()), 1.0)
            pmax, pmin = S(cf / pn), S(-cb / pn)
        n.add("Link", f"{a}-{b}", bus0=a, bus1=b, carrier="interconnector", p_nom=pn, efficiency=1.0,
              p_max_pu=pmax, p_min_pu=pmin)
    return n


def solve(n) -> None:
    logging.getLogger("linopy").setLevel(logging.WARNING)
    logging.getLogger("pypsa").setLevel(logging.WARNING)
    status, cond = n.optimize(solver_name="highs", include_objective_constant=False,
                              solver_options={"output_flag": False})
    if status != "ok":
        raise RuntimeError(f"solver status {status} ({cond})")


# ---------------------------------------------------------------- results
@dataclass
class PypsaResult:
    year: int
    settings: dict
    hourly: pd.DataFrame      # MEF, response by zone/fuel, prices, flows, CO2, curtailment, slack
    dispatch: pd.DataFrame    # base-case MW per generator


def _extract(n, tr: pd.DataFrame, hours: pd.DatetimeIndex) -> dict:
    p = n.generators_t.p.set_axis(hours)
    ef = tr.set_index("id")["ef_t_per_mwh_el"].reindex(p.columns.str.removesuffix(ABOVE)).fillna(0.0)
    ef.index = p.columns
    zone = n.generators["bus"]
    fuel = n.generators["carrier"]
    co2 = (p * ef).T.groupby(zone).sum().T
    gen_zf = p.T.groupby([zone, fuel]).sum().T
    return {"p": p, "co2": co2, "gen_zf": gen_zf,
            "price": n.buses_t.marginal_price[list(ZONES)].set_axis(hours),
            "flow": n.links_t.p0.set_axis(hours)}


def months_of(index: pd.DatetimeIndex) -> list[pd.DatetimeIndex]:
    m = index.tz_convert(TZ).tz_localize(None).to_period("M")
    return [index[m == k] for k in m.unique()]


def run_year(year: int, delta_mw: float = 10.0, floor: bool = True, cost: str = "main",
             p_max: str = "cap7d_soft", link_q: float | str = 0.99, fix_links: bool = False,
             inp: dict | None = None, months: list | None = None) -> PypsaResult:
    """Base + perturbed (BE demand + delta_mw) solve per month; hourly MEF and response."""
    inp = inp if inp is not None else load_inputs(year, cost, p_max, link_q)
    tr = inp["tranches"]
    chunks = months if months is not None else months_of(inp["demand"].index)
    rows, disp = [], []
    for hours in chunks:
        res = {}
        for tag, extra in (("base", 0.0), ("pert", delta_mw)):
            n = build_network(inp, hours, extra_be_mw=extra, floor=floor, fix_links=fix_links)
            solve(n)
            res[tag] = _extract(n, tr, hours)
        b, q = res["base"], res["pert"]
        p_b, p_q = b["p"], q["p"]
        shed = [f"{z} shedding" for z in ZONES]
        dump = [f"{z} dump" for z in ZONES]
        renn = [f"{z} renewables" for z in ZONES]
        d_shed = p_q[shed].sum(axis=1) - p_b[shed].sum(axis=1)
        d_dump = p_q[dump].sum(axis=1) - p_b[dump].sum(axis=1)
        d_co2 = q["co2"].sum(axis=1) - b["co2"].sum(axis=1)
        slack_ok = (d_shed.abs() <= SHED_TOL_MW) & (d_dump.abs() <= SHED_TOL_MW)
        mef = (d_co2 / delta_mw * 1000.0).where(slack_ok)
        h = pd.DataFrame({"mef_g_per_kwh": mef, "shed_response_mw": d_shed, "dump_response_mw": d_dump,
                          "co2_t": b["co2"].sum(axis=1),
                          "shedding_mw": p_b[shed].sum(axis=1), "dump_mw": -p_b[dump].sum(axis=1),
                          "above_cap_mw": p_b[[c for c in p_b if c.endswith(ABOVE)]].sum(axis=1)}, index=hours)
        avail_ren = inp["renewables"].loc[hours, list(ZONES)].clip(lower=0)
        for z in ZONES:
            h[f"price_{z}"] = b["price"][z]
            h[f"co2_t_{z}"] = b["co2"][z] if z in b["co2"] else 0.0
            h[f"d_co2_t_{z}"] = (q["co2"][z] - b["co2"][z]) if z in b["co2"] else 0.0
            h[f"curtailed_mw_{z}"] = avail_ren[z] - p_b[f"{z} renewables"]
        dg = (q["gen_zf"] - b["gen_zf"]) / delta_mw
        for (z, f) in dg.columns:
            if f != "load":
                h[f"resp_{z}_{f}"] = dg[(z, f)]
        dp = (p_q - p_b).drop(columns=shed + dump + renn, errors="ignore")
        h["marginal_tranche"] = dp.abs().idxmax(axis=1).where(dp.abs().max(axis=1) > 1e-6)
        for lk in b["flow"]:
            h[f"flow_{lk}"] = b["flow"][lk]
        rows.append(h)
        disp.append(p_b)
    hourly = pd.concat(rows).sort_index()
    resp_cols = [c for c in hourly if c.startswith("resp_")]
    zone_resp = pd.DataFrame({z: hourly[[c for c in resp_cols if c.startswith(f"resp_{z}_")]].sum(axis=1)
                              for z in ZONES})
    hourly["marginal_zone"] = zone_resp.abs().idxmax(axis=1).where(zone_resp.abs().max(axis=1) > 1e-6)
    settings = dict(delta_mw=delta_mw, floor=floor, cost=cost, p_max=p_max, link_q=link_q, fix_links=fix_links)
    return PypsaResult(year, settings, hourly, pd.concat(disp).sort_index())


def variant_tag(s: dict) -> str:
    parts = [f"d{s['delta_mw']:g}", "floor" if s["floor"] else "nofloor", f"cost-{s['cost']}",
             f"pmax-{s['p_max']}", f"link-{s['link_q']}"]
    if s["fix_links"]:
        parts.append("fixlinks")
    return "_".join(parts)

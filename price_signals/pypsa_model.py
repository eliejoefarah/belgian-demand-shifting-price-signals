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
one LP (HiGHS) and the result equals a full-year solve. Option uc="be" (25 Nov): the 10 BE merit
units get linearised unit commitment (ENTSO-E PEMMDB parameters, uc_params.csv); hours are then
linked within each month, and commitment is not carried across month boundaries (PyPSA default
initial state set to off and free to start). Start-up fuel CO2 is not counted in co2.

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
INPUTS_FC = ROOT / "data" / "pypsa_inputs_forecast"   # item 5: inputs as known at 14:00 D-1 (pypsa_forecast_inputs)
TZ = "Europe/Brussels"
ZONES = ("BE", "FR", "NL", "DE_LU", "GB")
BORDERS = (("BE", "FR"), ("BE", "NL"), ("BE", "DE_LU"), ("BE", "GB"),
           ("FR", "DE_LU"), ("FR", "GB"), ("NL", "DE_LU"), ("NL", "GB"))
SLACK_COST = 100_000.0     # PyPSA-Eur load_shedding / load_sinks default_cost
SLACK_P_NOM = 1e6
NOISE_SEED = 123           # PyPSA-Eur solving.options.seed
SHED_TOL_MW = 1e-3
ABOVE = "|above_cap"       # suffix of the soft-cap last-resort generators
# Unit commitment (temp_phase3_log.md, "Unit-commitment design", 25 Nov): ENTSO-E PEMMDB standard thermal
# characteristics (ERAA 2023 data release, "ERAA2023 PEMMDB Generation.xlsx", sheet "Thermal Properties",
# data/raw/entsoe_eraa/), copied to uc_params.csv. Linearised (relaxed) commitment, warm starts.
UC_PARAMS = Path(__file__).with_name("uc_params.csv")
UC_START = "warm"
UC_SCOPES = ("be",)        # step 1: the 10 BE merit units; step 2 ("all") not built yet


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


def load_inputs(year: int, cost: str = "main", p_max: str = "cap7d_soft", link_q: float | str = 0.99,
                fr_nuclear_observed: bool = False, np_box: str | None = None, maxbex: bool = False) -> dict:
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
           "p_min": pmin[tr["id"]], "cost": cst[tr["id"]], "link_cap": cap, "flows": flows,
           "prices": _read(d / "prices.csv")}
    if p_max == "cap7d_soft":
        main = _read(d / "p_max.csv")[tr["id"]]
        out["p_above"] = (main - out["p_max"]).clip(lower=0)
    if fr_nuclear_observed:
        # item 6 diagnostic (25 Nov): FR nuclear available only up to what it actually generated (ENTSO-E,
        # split over tranches by their share), no above-cap part. Uses realised output: a test of the
        # "FR nuclear availability too high" hypothesis, not a deployable setting.
        from price_signals.zone_inputs import entsoe_generation
        obs = entsoe_generation("FR", year, bal.index)[0]["Nuclear"].clip(lower=0)
        ids = tr.loc[(tr["zone"] == "FR") & (tr["fuel"] == "nuclear"), ["id", "share"]]
        for r in ids.itertuples(index=False):
            out["p_max"][r.id] = obs.to_numpy() * float(r.share)
            if "p_above" in out:
                out["p_above"][r.id] = 0.0
    if np_box:
        out["np_box"] = load_np_box(year, bal.index, np_box)
    if maxbex:
        mb = load_maxbex(year, bal.index)
        for col in MAXBEX_LINKS:
            if col in mb:
                out["link_cap"][col] = np.fmin(out["link_cap"][col], mb[col].clip(lower=0))   # NaN -> keep p99
    return out


def load_forecast_inputs(year: int, p_max: str = "cap7d_soft", scope: str = "all") -> dict:
    """Item 5: the dict build_network expects, from data/pypsa_inputs_forecast/{year}/ (inputs as known at
    14:00 Brussels D-1; scripts/build_pypsa_forecast_inputs.py). Main cost only, link limits = trailing 30-day p99.
    `flows` = observed flows (not a model input; only for scoring and the fix_links diagnostics, not allowed here).
    scope "be" (decomposition run): BE demand, renewables, availability and costs as forecast, the other zones at
    their backcast (actual) values; link limits stay trailing."""
    if scope not in ("all", "be"):
        raise ValueError("scope must be all or be")
    if p_max not in ("cap7d_soft", "main"):
        raise ValueError("forecast inputs exist for p_max cap7d_soft and main only")
    d = INPUTS_FC / str(year)
    tr = pd.read_csv(d / "tranches.csv")
    main = _read(d / "p_max.csv")[tr["id"]]
    out = {"demand": _read(d / "demand.csv"), "renewables": _read(d / "renewables.csv"), "tranches": tr,
           "p_max": _read(d / ("p_max.csv" if p_max == "main" else "p_max_cap7d.csv"))[tr["id"]],
           "p_min": _read(d / "p_min_floor.csv")[tr["id"]], "cost": _read(d / "cost_main.csv")[tr["id"]],
           "link_cap": _read(d / "link_p_max.csv"), "flows": _read(INPUTS / str(year) / "flows_observed.csv"),
           "prices": _read(d / "prices.csv")}
    if p_max == "cap7d_soft":
        out["p_above"] = (main - out["p_max"]).clip(lower=0)
    if scope == "be":
        act = load_inputs(year, "main", p_max, 0.99)
        other = [z for z in ZONES if z != "BE"]
        out["demand"][other] = act["demand"][other]
        out["renewables"][other] = act["renewables"][other]
        ids = tr.loc[tr["zone"] != "BE", "id"]
        for k in ("p_max", "p_min", "cost") + (("p_above",) if "p_above" in out else ()):
            out[k][ids] = act[k][ids]
    return out


# Core AC borders among the modelled zones, both directions (ALEGrO BE-DE_LU and the GB links keep their limits)
MAXBEX_LINKS = ("BE->FR", "FR->BE", "BE->NL", "NL->BE", "FR->DE_LU", "DE_LU->FR", "NL->DE_LU", "DE_LU->NL")


def load_maxbex(year: int, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hourly JAO MaxBex per border direction (MW; Core from 9 Jun 2022, CWE before;
    scripts/download_jao_maxbex.py) on `index`, NaN where not published."""
    df = pd.read_csv(ROOT / "data" / "raw" / "jao" / f"maxbex_{year}.csv", index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df.drop(columns="source", errors="ignore").reindex(index)


NP_BOX_LINKS = {"be": ("BE-FR", "BE-NL")}   # Core net position of BE: AC borders only (ALEGrO = ALBE hub, GB not Core)


def load_np_box(year: int, index: pd.DatetimeIndex, scope: str = "be") -> pd.DataFrame:
    """Hourly [min, max] of BE's day-ahead net position in the flow-based domain (JAO; Core from 9 Jun 2022, CWE
    before; scripts/download_jao_minmax_np.py), MW, + = export, on `index` (NaN where not published -> no box)."""
    if scope not in NP_BOX_LINKS:
        raise ValueError(f"np_box={scope!r}: only {tuple(NP_BOX_LINKS)}")
    f = ROOT / "data" / "raw" / "jao" / f"minmax_np_{year}.csv"
    df = pd.read_csv(f, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df[["min_BE", "max_BE"]].reindex(index)


def np_box_constraint(inp: dict, hours: pd.DatetimeIndex, scope: str = "be"):
    """extra_functionality for n.optimize: lo_t <= sum of BE's Core links' flows (BE -> neighbour) <= hi_t.
    The box is clipped to what those links can carry that hour (so it never makes the LP infeasible); hours
    without a published box, or where the clipped box is empty, get no constraint."""
    links = NP_BOX_LINKS[scope]
    box = inp["np_box"].loc[hours]
    cap_out = sum(inp["link_cap"].loc[hours, l.replace("-", "->")] for l in links)
    cap_in = sum(inp["link_cap"].loc[hours, "->".join(l.split("-")[::-1])] for l in links)
    lo = np.maximum(box["min_BE"].to_numpy(float), -cap_in.to_numpy(float))
    hi = np.minimum(box["max_BE"].to_numpy(float), cap_out.to_numpy(float))
    ok = np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
    snap = pd.DatetimeIndex(hours).tz_convert("UTC").tz_localize(None)

    def extra(n, sns):
        if not ok.any():
            return
        p = n.model["Link-p"].sel(name=list(links)).sum("name")
        keep = snap[ok]
        p = p.sel(snapshot=keep)
        import xarray as xr
        n.model.add_constraints(p >= xr.DataArray(lo[ok], coords={"snapshot": keep}), name="np_box_lower")
        n.model.add_constraints(p <= xr.DataArray(hi[ok], coords={"snapshot": keep}), name="np_box_upper")
    return extra


# ---------------------------------------------------------------- unit commitment
def uc_category(fuel: str, eta: float, family: str = "CCGT", params: pd.DataFrame | None = None) -> pd.Series:
    """PEMMDB category of a unit: the row of `fuel` and `family` (CCGT, OCGT, conventional for gas)
    whose efficiency range (NCV) holds eta, else the nearest range (gaps such as 52-53 %)."""
    p = params if params is not None else pd.read_csv(UC_PARAMS)
    c = p[p["fuel"] == fuel]
    if fuel == "gas":
        c = c[c["category"].str.contains(family)]
    if c.empty:
        raise ValueError(f"no PEMMDB category for {fuel} / {family}")
    dist = np.maximum(c["eta_low"] - eta, 0) + np.maximum(eta - c["eta_high"], 0)
    return c.loc[dist.idxmin()]


def start_up_cost(cat: pd.Series, p_nom: float, fuel_eur_per_mwh: pd.Series, co2_eur_per_t: pd.Series,
                  fuel: str, start: str = UC_START) -> pd.Series:
    """EUR per start of a p_nom-MW unit, per hour: p_nom x (start fuel GJ/MW x (fuel price + CO2 price x
    fuel CO2 factor) + fixed EUR/MW). Fuel prices in EUR/MWh (NCV) -> /3.6 per GJ."""
    from price_signals.fuel_prices import IPCC_T_CO2_PER_MWH
    gj = float(cat[f"start_fuel_gj_per_mw_{start}"])
    fix = float(cat[f"start_fix_eur_per_mw_{start}"])
    per_gj = fuel_eur_per_mwh / 3.6 + co2_eur_per_t * IPCC_T_CO2_PER_MWH[fuel] / 3.6
    return p_nom * (gj * per_gj + fix)


# ---------------------------------------------------------------- network
def _noise(names) -> pd.Series:
    """PyPSA-Eur noisy_costs: 1e-2 + 2e-3 (U - 0.5), one draw per name, independent of
    which subset of components is built (seeded by the sorted name list)."""
    names = sorted(names)
    rng = np.random.default_rng(NOISE_SEED)
    return pd.Series(1e-2 + 2e-3 * (rng.random(len(names)) - 0.5), index=names)


def build_network(inp: dict, hours: pd.DatetimeIndex, extra_be_mw: float = 0.0, floor: bool = True,
                  fix_links: bool | str = False, uc: str | None = None):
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
    if uc is not None and uc not in UC_SCOPES:
        raise ValueError(f"uc={uc!r}: only {UC_SCOPES} built so far")
    params = pd.read_csv(UC_PARAMS) if uc else None
    for r in tr.itertuples(index=False):
        pmx = inp["p_max"].loc[hours, r.id].clip(lower=0)
        pn = float(pmx.max())
        if pn <= 0:
            continue
        kw = {}
        if uc == "be" and r.zone == "BE":
            # BE merit units have no floor (p_min 0); commitment: min stable output when on, min up/down
            # times, start-up cost (warm start, BE gas price + EU carbon price of the start fuel)
            cat = uc_category(r.fuel, float(r.eta), "CCGT", params)
            pr = inp["prices"].loc[hours]
            # cost of one start split half at start-up, half at shut-down: same cost per on/off cycle,
            # and equal start/shut costs let PyPSA tighten the linear relaxation (Hua et al. formulation)
            half = S(start_up_cost(cat, pn, pr["gas_BE"], pr["co2_eu"], r.fuel) / 2)
            kw = dict(committable=True, p_min_pu=float(cat["min_stable_pu"]),
                      min_up_time=int(cat["min_on_h"]), min_down_time=int(cat["min_off_h"]),
                      start_up_cost=half, shut_down_cost=half,
                      # each month starts with the unit off and free to start (PyPSA's default "on for 1 h"
                      # forces a unit in outage at the month start to stay on: infeasible, 2022 run)
                      up_time_before=0, down_time_before=int(cat["min_off_h"]))
        else:
            kw["p_min_pu"] = S(inp["p_min"].loc[hours, r.id].clip(lower=0).clip(upper=pmx) / pn) if floor else 0.0
        n.add("Generator", r.id, bus=r.zone, carrier=r.fuel, p_nom=pn, p_max_pu=S(pmx / pn),
              marginal_cost=S(inp["cost"].loc[hours, r.id] + noise[r.id]), **kw)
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
        # fix_links: True/"all" = every border at its observed flow; "be" = only the 4 BE borders;
        # "other" = only the 4 borders between neighbours (item 6 diagnostics, 25 Nov);
        # "gb" = the 3 GB links (explicit day-ahead auctions since 2021, not price-coupled: check 1, 25 Nov)
        on_be = "BE" in (a, b)
        fixed = (fix_links in (True, "all") or (fix_links == "be" and on_be) or (fix_links == "other" and not on_be)
                 or (fix_links == "gb" and "GB" in (a, b)))
        if fixed:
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


def solve(n, uc: str | None = None, extra=None) -> None:
    """LP solve (HiGHS). With unit commitment, its linearised form (status in [0, 1]) keeps it an LP."""
    logging.getLogger("linopy").setLevel(logging.WARNING)
    logging.getLogger("pypsa").setLevel(logging.WARNING)
    status, cond = n.optimize(solver_name="highs", include_objective_constant=False,
                              linearized_unit_commitment=uc is not None, extra_functionality=extra,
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
             p_max: str = "cap7d_soft", link_q: float | str = 0.99, fix_links: bool | str = False,
             inp: dict | None = None, months: list | None = None, uc: str | None = None,
             fr_nuclear_observed: bool = False, np_box: str | None = None, maxbex: bool = False,
             forecast: bool | str = False) -> PypsaResult:
    """Base + perturbed (BE demand + delta_mw) solve per month; hourly MEF and response."""
    if inp is None:
        inp = load_forecast_inputs(year, p_max, "be" if forecast == "be" else "all") if forecast else load_inputs(year, cost, p_max, link_q,
                                                                             fr_nuclear_observed, np_box, maxbex)
    tr = inp["tranches"]
    chunks = months if months is not None else months_of(inp["demand"].index)
    rows, disp = [], []
    for hours in chunks:
        res = {}
        for tag, extra in (("base", 0.0), ("pert", delta_mw)):
            n = build_network(inp, hours, extra_be_mw=extra, floor=floor, fix_links=fix_links, uc=uc)
            solve(n, uc, np_box_constraint(inp, hours, np_box) if np_box else None)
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
    settings = dict(delta_mw=delta_mw, floor=floor, cost=cost, p_max=p_max, link_q=link_q, fix_links=fix_links,
                    uc=uc, fr_nuclear_observed=fr_nuclear_observed, np_box=np_box, maxbex=maxbex,
                    forecast=forecast)
    return PypsaResult(year, settings, hourly, pd.concat(disp).sort_index())


def variant_tag(s: dict) -> str:
    parts = [f"d{s['delta_mw']:g}", "floor" if s["floor"] else "nofloor", f"cost-{s['cost']}",
             f"pmax-{s['p_max']}", f"link-{s['link_q']}"]
    if s["fix_links"] in (True, "all"):
        parts.append("fixlinks")                    # unchanged name of the earlier all-borders runs
    elif s["fix_links"]:
        parts.append(f"fixlinks-{s['fix_links']}")
    if s.get("fr_nuclear_observed"):
        parts.append("frnucobs")
    if s.get("np_box"):
        parts.append(f"npbox-{s['np_box']}")
    if s.get("maxbex"):
        parts.append("maxbex")
    if s.get("uc"):
        parts.append(f"uc-{s['uc']}")
    if s.get("forecast"):
        parts.append("fc" if s["forecast"] in (True, "all") else f"fc-{s['forecast']}")   # item 5: inputs at 14:00 D-1
    return "_".join(parts)

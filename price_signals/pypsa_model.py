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

Option anchor="be_nom" (30 Nov, Julian's import point; design temp_phase3_log.md "Anchored-BE-flows"): the 4 BE
links are fixed at Elia's day-ahead nominated net exchange (ods020) in the base solve; in the perturbed solve a BE
link may change by up to |delta| only where it had room in reality (observed BE price = the neighbour's within
ANCHOR_TAU; GB: headroom on the link in the direction needed): more BE load -> import more / export less, less BE load
(delta < 0, e.g. the fleet moving load away) -> import less / export more; the total change over all BE links is at
most |delta|, so the perturbation measures only the changed MWh (no re-plan of BE). `response()` gives the hourly
effect of any signed load-change series (Phase 5 re-solve score).

MEF_t = (CO2 of all 5 zones with BE demand + delta_mw - base CO2) / delta_mw, in g/kWh.
mc_response_eur_per_mwh = (generation cost with the perturbation - base cost) / delta_mw: the cost of serving the
extra BE MWh (equals the BE nodal price when the BE links are free).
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
ANCHORS = ("be_nom", "be_nom_cong")   # anchored BE links (Elia day-ahead nominations, ods020); see anchor_bounds
ANCHOR_TAU = 1.0           # EUR/MWh: BE and a neighbour "coupled" (room on the border) if their DA prices differ by <= this
BE_LINKS = ("BE-FR", "BE-NL", "BE-DE_LU", "BE-GB")
ELIA_COUNTRY = {"France": "FR", "Netherlands": "NL", "Germany": "DE_LU", "UnitedKingdom": "GB"}

# Scoring MEF (decided 30 Nov, temp_phase3_log.md "Follow-up 1"): PyPSA backcast, soft cap, BE links congested in
# reality fixed at Elia's DA nominations. Every evaluation of signals reads it through load_mef(); the other runs
# are the robustness set (be_nom = diagnostic only: asymmetric for load shifts).
RUNS = ROOT / "results" / "phase3" / "pypsa"
SOFT_TAG = "d10_floor_cost-main_pmax-cap7d_soft_link-0.99"
SCORING_TAG = SOFT_TAG + "_anchor-be_nom_cong"
REF_TAGS = {"cong": SCORING_TAG, "soft": SOFT_TAG}           # --ref choices of the signal evaluations
ROBUSTNESS_TAGS = {"cap7d_soft": SOFT_TAG, "be_nom": SOFT_TAG + "_anchor-be_nom"}


def load_hourly(year: int, tag: str = SCORING_TAG) -> pd.DataFrame | None:
    """Hourly output of a saved run (results/phase3/pypsa/{year}_{tag}_hourly.csv), UTC index; None if missing."""
    f = RUNS / f"{year}_{tag}_hourly.csv"
    if not f.exists():
        return None
    h = pd.read_csv(f, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True)
    return h


def load_mef(year: int, tag: str = SCORING_TAG) -> pd.Series | None:
    """Hourly MEF (g/kWh, NaN where a slack responds) of a saved run; default = the scoring MEF."""
    h = load_hourly(year, tag)
    return None if h is None else h["mef_g_per_kwh"]


def ref_suffix(ref: str) -> str:
    """Output-file suffix of a signal evaluation scored on REF_TAGS[ref]: '' for the scoring MEF, '_ref-soft' else."""
    if ref not in REF_TAGS:
        raise ValueError(f"ref={ref!r}: only {tuple(REF_TAGS)}")
    return "" if ref == "cong" else f"_ref-{ref}"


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


ANCHOR_SOURCES = ("ods020", "dayahead_market", "dayahead_market_gbfree")


def _market_schedule(year: int) -> pd.DataFrame:
    """ENTSO-E day-ahead scheduled commercial exchanges (SDAC result, ~12:57 D-1), net per border, + = BE export, MW,
    columns FR, NL, DE_LU, GB (scripts/download_be_scheduled_exchanges.py); NaN where nothing is published."""
    frames = []
    for y in (year - 1, year, year + 1):
        f = ROOT / "data" / f"entsoe_be_{y}_scheduled_dayahead.csv"
        if f.exists() or y == year:
            frames.append(_read(f))
    d = pd.concat(frames).sort_index()
    d = d[~d.index.duplicated()]
    out = {}
    for z in ("FR", "NL", "DE_LU", "GB"):
        ex, im = d.get(f"BE->{z}"), d.get(f"{z}->BE")
        if ex is None and im is None:
            continue
        both_nan = (ex.isna() if ex is not None else True) & (im.isna() if im is not None else True)
        net = ((ex.fillna(0) if ex is not None else 0) - (im.fillna(0) if im is not None else 0))
        out[z] = net.where(~both_nan)
    return pd.DataFrame(out).resample("h").mean()


def load_be_anchor(year: int, index: pd.DatetimeIndex, tau: float = ANCHOR_TAU, source: str = "ods020") -> dict:
    """Anchor for the 4 BE links on `index` (hourly, UTC):
    flow    = source "ods020" (scoring backcast): hourly mean of Elia's day-ahead nominated net exchange per border
              (ods020, export - import, MW, + = BE export; scripts/download_elia.py --only nominations_dayahead);
              source "dayahead_market" (day-ahead model, plan A3): ENTSO-E day-ahead scheduled exchanges = the market
              coupling result known ~12:57 D-1 (ods020 nominations close 14:30 D-1, after the 14:00 cutoff);
              columns BE_LINKS; files of year - 1 and year + 1 read too when present; NaN where nothing is published;
    coupled = observed day-ahead price of BE equal to the neighbour's within tau (FR, NL, DE_LU; NaN price -> False)."""
    if source not in ANCHOR_SOURCES:
        raise ValueError(f"source={source!r}: only {ANCHOR_SOURCES}")
    if source.startswith("dayahead_market"):
        w = _market_schedule(year)
        if source == "dayahead_market_gbfree":          # GB schedule = explicit-capacity nominations, timing unconfirmed
            w = w.drop(columns=["GB"], errors="ignore")
    else:
        frames = []
        for y in (year - 1, year, year + 1):
            f = ROOT / "data" / f"elia_nominations_dayahead_{y}.csv"
            if f.exists() or y == year:
                d = pd.read_csv(f, encoding="utf-8-sig")
                frames.append(d)
        d = pd.concat(frames, ignore_index=True)
        d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
        both_nan = d["export_value"].isna() & d["import_value"].isna()
        d["net"] = (d["export_value"].fillna(0) - d["import_value"].fillna(0)).where(~both_nan)
        d["zone"] = d["country"].map(ELIA_COUNTRY)
        w = d.dropna(subset=["zone"]).pivot_table(index="datetime", columns="zone", values="net", aggfunc="mean")
        w = w[~w.index.duplicated()].resample("h").mean()
    flow = pd.DataFrame({f"BE-{z}": w[z].reindex(index) if z in w else np.nan for z in ("FR", "NL", "DE_LU", "GB")},
                        index=index)
    pr = _read(INPUTS / str(year) / "da_prices_observed.csv").reindex(index)
    coupled = pd.DataFrame({z: ((pr["BE"] - pr[z]).abs() <= tau).fillna(False) for z in ("FR", "NL", "DE_LU")},
                           index=index)
    return {"flow": flow, "coupled": coupled}


def _attach_anchor(inp: dict, year: int, source: str = "ods020") -> None:
    """Add inp["be_anchor"] once. ods020 (backcast): missing nominations -> observed physical net flow.
    dayahead_market (day-ahead model): missing hours stay NaN (no observed flow may leak in); be_nom_cong then
    leaves that link free within its capacity."""
    if "be_anchor" in inp:
        return
    a = load_be_anchor(year, inp["demand"].index, source=source)
    a["source"] = source
    if source != "ods020":
        a["filled_link_hours"] = 0
        a["missing_link_hours"] = int(a["flow"].isna().sum().sum())
        inp["be_anchor"] = a
        return
    filled = 0
    for lk in BE_LINKS:
        x, y = lk.split("-", 1)
        obs = inp["flows"][f"{x}->{y}"] - inp["flows"][f"{y}->{x}"]
        miss = a["flow"][lk].isna()
        filled += int(miss.sum())
        a["flow"].loc[miss, lk] = obs[miss]
    a["filled_link_hours"] = filled
    inp["be_anchor"] = a


def _per_hour(x, hours: pd.DatetimeIndex) -> pd.Series:
    """A scalar or an hourly Series as a float Series on `hours` (MW)."""
    if isinstance(x, pd.Series):
        return x.reindex(hours).astype(float).fillna(0.0)
    return pd.Series(float(x), index=hours)


def anchor_bounds(inp: dict, hours: pd.DatetimeIndex, delta_mw, mode: str = "be_nom") -> tuple[dict, dict]:
    """(base, perturbed) bounds {link: (lo, hi)} on the BE-export flow of the 4 BE links, for a signed BE load change
    delta_mw (scalar or hourly Series, MW). Base: fixed at the nomination. Perturbed, only where the link had room
    (coupled price for FR/NL/DE_LU; GB: headroom on the link in the direction needed):
      delta > 0 (more BE load):  [nom - delta, nom]   (import more / export less)
      delta < 0 (less BE load):  [nom, nom + |delta|] (import less / export more)
    Links without room stay at the nomination.
    mode "be_nom_cong" (30 Nov, fixes the up/down asymmetry of "be_nom"): only the borders that were congested in
    reality are fixed at the nomination (FR/NL/DE_LU with BE price != neighbour price; GB always: explicit auction);
    a border with equal prices is free within its link capacity in BOTH solves, so the base is an equilibrium inside
    each coupled cluster and +delta / -delta find the same marginal unit (no joint constraint needed)."""
    a = inp["be_anchor"]
    if mode == "be_nom_cong":
        base = {}
        for lk in BE_LINKS:
            z = lk.split("-", 1)[1]
            nom = a["flow"].loc[hours, lk].astype(float)
            cap_out = inp["link_cap"].loc[hours, f"BE->{z}"].astype(float)
            cap_in = inp["link_cap"].loc[hours, f"{z}->BE"].astype(float)
            free = nom.isna()                                   # no anchor published (day-ahead source only)
            if z != "GB":
                free = free | a["coupled"].loc[hours, z].astype(bool)
            base[lk] = (nom.where(~free, -cap_in), nom.where(~free, cap_out))
        return base, base
    d = _per_hour(delta_mw, hours)
    up, down = d.clip(lower=0), (-d).clip(lower=0)
    base, pert = {}, {}
    for lk in BE_LINKS:
        z = lk.split("-", 1)[1]
        nom = a["flow"].loc[hours, lk].astype(float)
        if z == "GB":
            room_in = (-nom + up) <= inp["link_cap"].loc[hours, "GB->BE"] + 1e-9      # import headroom
            room_out = (nom + down) <= inp["link_cap"].loc[hours, "BE->GB"] + 1e-9    # export headroom
        else:
            room_in = room_out = a["coupled"].loc[hours, z].astype(bool)
        base[lk] = (nom, nom)
        pert[lk] = (nom - up * room_in.astype(float), nom + down * room_out.astype(float))
    return base, pert


def anchor_joint_constraint(nom_total: pd.Series, delta_mw):
    """extra_functionality: the total change of the BE links' BE-export flow stays within the BE load change:
    delta > 0: sum p >= sum nom - delta (extra import <= delta); delta < 0: sum p <= sum nom + |delta|."""
    hours = pd.DatetimeIndex(nom_total.index)
    snap = hours.tz_convert("UTC").tz_localize(None)
    d = _per_hour(delta_mw, hours).to_numpy(float)
    nt = nom_total.to_numpy(float)

    def extra(n, sns):
        import xarray as xr
        p = n.model["Link-p"].sel(name=list(BE_LINKS)).sum("name")
        for mask, name, ge in ((d >= 0, "anchor_extra_import", True), (d < 0, "anchor_extra_export", False)):
            if not mask.any():
                continue
            keep = snap[mask]
            rhs = xr.DataArray((nt - d)[mask], coords={"snapshot": keep})     # nom - delta (= nom + |delta| if delta < 0)
            pk = p.sel(snapshot=keep)
            n.model.add_constraints(pk >= rhs if ge else pk <= rhs, name=name)
    return extra


def _chain(*fs):
    fs = [f for f in fs if f is not None]
    if not fs:
        return None

    def extra(n, sns):
        for f in fs:
            f(n, sns)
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


def build_network(inp: dict, hours: pd.DatetimeIndex, extra_be_mw=0.0, floor: bool = True,
                  fix_links: bool | str = False, uc: str | None = None, be_bounds: dict | None = None):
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
        dem = inp["demand"].loc[hours, z] + (_per_hour(extra_be_mw, hours) if z == "BE" else 0.0)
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
        if be_bounds is not None and f"{a}-{b}" in be_bounds:
            lo, hi = be_bounds[f"{a}-{b}"]           # anchor (BE-export flow, MW): fixed or [nom - delta, nom]
            pn = max(float(np.abs(lo).max()), float(np.abs(hi).max()), 1.0)
            pmax, pmin = S(hi / pn), S(lo / pn)
        elif fixed:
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
    mc = n.get_switchable_as_dense("Generator", "marginal_cost").set_axis(hours)[p.columns]
    return {"p": p, "co2": co2, "gen_zf": gen_zf, "cost": (p * mc).sum(axis=1),
            "price": n.buses_t.marginal_price[list(ZONES)].set_axis(hours),
            "flow": n.links_t.p0.set_axis(hours)}


def response(inp: dict, hours: pd.DatetimeIndex, extra_be_mw, anchor: str | None = None, floor: bool = True,
             fix_links: bool | str = False, uc: str | None = None, year: int | None = None) -> pd.DataFrame:
    """Hourly effect of a BE load change (scalar or hourly Series, MW, either sign) on `hours`: base solve vs
    perturbed solve, same settings. Columns: extra_be_mw, d_co2_t (5 zones), d_co2_t_<zone>, d_cost_eur, slack_ok
    (shedding and dump unchanged). The Phase 5 re-solve score is d_co2_t summed over hours (hours are independent
    without unit commitment). anchor="be_nom" needs `year` (to load the Elia files) unless inp already has be_anchor."""
    tr = inp["tranches"]
    d = _per_hour(extra_be_mw, hours)
    if anchor is not None:
        if anchor not in ANCHORS:
            raise ValueError(f"anchor={anchor!r}: only {ANCHORS}")
        if "be_anchor" not in inp:
            if year is None:
                raise ValueError("anchor needs year (or inp['be_anchor'])")
            _attach_anchor(inp, year)
    bounds = anchor_bounds(inp, hours, d, anchor) if anchor else (None, None)
    res = {}
    for (tag, extra), bb in zip((("base", 0.0), ("pert", d)), bounds):
        n = build_network(inp, hours, extra_be_mw=extra, floor=floor, fix_links=fix_links, uc=uc, be_bounds=bb)
        joint = (anchor_joint_constraint(inp["be_anchor"]["flow"].loc[hours, list(BE_LINKS)].sum(axis=1), d)
                 if anchor == "be_nom" and tag == "pert" else None)
        solve(n, uc, joint)
        res[tag] = _extract(n, tr, hours)
    b, q = res["base"], res["pert"]
    shed = [f"{z} shedding" for z in ZONES]
    dump = [f"{z} dump" for z in ZONES]
    ok = (((q["p"][shed].sum(axis=1) - b["p"][shed].sum(axis=1)).abs() <= SHED_TOL_MW)
          & ((q["p"][dump].sum(axis=1) - b["p"][dump].sum(axis=1)).abs() <= SHED_TOL_MW))
    out = pd.DataFrame({"extra_be_mw": d, "d_co2_t": q["co2"].sum(axis=1) - b["co2"].sum(axis=1),
                        "d_cost_eur": q["cost"] - b["cost"], "slack_ok": ok}, index=hours)
    for z in ZONES:
        out[f"d_co2_t_{z}"] = (q["co2"][z] - b["co2"][z]) if z in b["co2"] else 0.0
    return out


def months_of(index: pd.DatetimeIndex) -> list[pd.DatetimeIndex]:
    m = index.tz_convert(TZ).tz_localize(None).to_period("M")
    return [index[m == k] for k in m.unique()]


def run_year(year: int, delta_mw: float = 10.0, floor: bool = True, cost: str = "main",
             p_max: str = "cap7d_soft", link_q: float | str = 0.99, fix_links: bool | str = False,
             inp: dict | None = None, months: list | None = None, uc: str | None = None,
             fr_nuclear_observed: bool = False, np_box: str | None = None, maxbex: bool = False,
             forecast: bool | str = False, anchor: str | None = None,
             anchor_source: str = "ods020") -> PypsaResult:
    """Base + perturbed (BE demand + delta_mw) solve per month; hourly MEF and response."""
    if inp is None:
        inp = load_forecast_inputs(year, p_max, "be" if forecast == "be" else "all") if forecast else load_inputs(year, cost, p_max, link_q,
                                                                             fr_nuclear_observed, np_box, maxbex)
    tr = inp["tranches"]
    if anchor is not None:
        if anchor not in ANCHORS:
            raise ValueError(f"anchor={anchor!r}: only {ANCHORS}")
        if fix_links:
            raise ValueError("anchor and fix_links both set the BE links: use one")
        _attach_anchor(inp, year, anchor_source)
    chunks = months if months is not None else months_of(inp["demand"].index)
    rows, disp = [], []
    for hours in chunks:
        res = {}
        bounds = anchor_bounds(inp, hours, delta_mw, anchor) if anchor else (None, None)
        for (tag, extra), bb in zip((("base", 0.0), ("pert", delta_mw)), bounds):
            n = build_network(inp, hours, extra_be_mw=extra, floor=floor, fix_links=fix_links, uc=uc, be_bounds=bb)
            joint = (anchor_joint_constraint(inp["be_anchor"]["flow"].loc[hours, list(BE_LINKS)].sum(axis=1), delta_mw)
                     if anchor == "be_nom" and tag == "pert" else None)
            solve(n, uc, _chain(np_box_constraint(inp, hours, np_box) if np_box else None, joint))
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
        mc_resp = ((q["cost"] - b["cost"]) / delta_mw).where(slack_ok)
        h = pd.DataFrame({"mef_g_per_kwh": mef, "mc_response_eur_per_mwh": mc_resp,
                          "shed_response_mw": d_shed, "dump_response_mw": d_dump,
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
                    forecast=forecast, anchor=anchor, anchor_source=anchor_source if anchor else None,
                    anchor_filled_link_hours=inp["be_anchor"]["filled_link_hours"] if anchor else None,
                    anchor_missing_link_hours=inp["be_anchor"].get("missing_link_hours") if anchor else None)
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
    if s.get("anchor"):
        parts.append(f"anchor-{s['anchor']}")                 # 30 Nov: BE links anchored on DA nominations
        if s.get("anchor_source") not in (None, "ods020"):
            parts.append("dam" if s["anchor_source"] == "dayahead_market" else "dam-gbfree")   # plan A3
    return "_".join(parts)

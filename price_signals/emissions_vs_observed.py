"""Dispatch-model CO2 vs observed CO2 (Julian 19 Nov, item 4: "where does the PyPSA model go off?").

Three models: option (a) (BE merit order of the 10 CCGTs, price_signals.dispatch_model) and the
5-zone PyPSA model in its two variants (cap7d_soft = default, main = uncapped), read from the saved
runs in results/phase3/pypsa/. Two observed references:

1. "observed generation x rates" (obs_gen): the observed hourly output of the SAME plants the model
   dispatches, times the SAME emission rates. BE: the 10 merit units (ENTSO-E per unit) x their
   measured rate (EU ETS t / ENTSO-E MWh). FR/NL/DE_LU: ENTSO-E generation per dispatchable type
   (gap-filled as in the PyPSA inputs), GB: Elexon FUELHH, each x the zone's tranche-share-weighted
   mean rate of that type (price_signals.empirical_mef.type_factors). Hourly, so per zone x fuel x
   month. model - obs_gen = dispatch error (how much each fuel ran, and in PyPSA also which vintage
   tranche: the model uses per-tranche rates, the observed side the mean rate of the type).
2. "reported" (annual): EU ETS verified emissions of power installations (euets.info EUTL, Oct 2024;
   range NACE 35.11 electricity production .. all NACE 35; DE_LU = DE + LU), GB = DESNZ Table 1.3
   power stations coal + petroleum + gas minus Northern Ireland electricity supply (NISRA/DAERA),
   BE also the ETS emissions of the 10 merit units (be_units.csv). The targets were fixed on 15 Nov
   (temp_phase3_log.md 5.68). Only GB has a fuel split (UK incl. NI).
   obs_gen - reported = rate/scope error. Scope: the models dispatch only nuclear, gas, coal,
   lignite and oil plants; CHP, "Other", waste and the BE non-merit gas are fixed inputs with no CO2
   in the model, while ETS NACE 35 includes them (and heat from CHP). So a second observed estimate,
   obs_all_types (every ENTSO-E type x empirical_mef factors, incl. Other 575 g/kWh), is also
   compared with the reported totals.

Output: one long table, one row per (comparison, year, model, zone, fuel, period, quantity,
reference): value, reference_value, diff = value - reference_value, err_pct = 100 diff / reference.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import dispatch_model as dm
from price_signals import empirical_mef as em
from price_signals import zone_inputs as zi
from price_signals.units import load_units

ROOT = Path(__file__).resolve().parents[1]
PYPSA_DIR = ROOT / "results" / "phase3" / "pypsa"
EUTL_ZIP = ROOT / "data" / "raw" / "euets" / "eutl_2024_202410.zip"
DESNZ = ROOT / "data" / "raw" / "desnz_final_ghg_emissions_tables_2024.xlsx"
NISRA = ROOT / "data" / "raw" / "nisra_ni_ghg_inventory_1990_2023_bulletin.html"
ZONES = em.ZONES
TZ = "Europe/Brussels"
FUELS = ("nuclear", "gas", "hard_coal", "lignite", "oil")
TYPE_FUEL = zi.DISPATCHABLE                              # ENTSO-E type -> fuel
PYPSA_VARIANTS = {"pypsa_cap7d_soft": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99",
                  "pypsa_main": "d10_floor_cost-main_pmax-main_link-0.99",
                  # unit commitment step 1 (BE merit units), 25 Nov; used only where its run files exist
                  "pypsa_cap7d_soft_uc_be": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99_uc-be",
                  # 30 Nov: BE links anchored on Elia's day-ahead nominations; used only where its run files exist
                  "pypsa_cap7d_soft_anchor_be_nom": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99_anchor-be_nom",
                  "pypsa_cap7d_soft_anchor_be_nom_cong": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99_anchor-be_nom_cong"}
EUTL_COUNTRIES = {"BE": ["BE"], "FR": ["FR"], "NL": ["NL"], "DE_LU": ["DE", "LU"]}
# NISRA/DAERA NI GHG inventory 1990-2023 bulletin, section "Electricity Supply": "Emissions decreased
# by 0.9 MtCO2e (28.8%) compared to 2022 for production of electricity" -> 2022 = 0.9 / 0.288, 2023 = 2022 - 0.9 (MtCO2e, used as CO2;
# the CO2-only cross-check 18.9 % x 11.2 = 2.1 Mt for 2023 agrees, temp_phase3_log.md 5.68)
NISRA_QUOTE = "Emissions decreased by 0.9 MtCO2e (28.8%) compared to 2022 for production of electricity"
NI_ELEC_MT = {2022: 0.9 / 0.288, 2023: 0.9 / 0.288 - 0.9}
DESNZ_ROWS = {"hard_coal": "Power stations - coal", "oil": "Power stations - petroleum",
              "gas": "Power stations - gas"}


# ------------------------------------------------------------------ model and observed hourly t / MWh
def _index(year: int) -> pd.DatetimeIndex:
    return em._inputs(year, "balance.csv").index


def pypsa_hourly(year: int, tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model generation (MW) and CO2 (t/h) per zone|fuel, regular + above-cap parts of each tranche."""
    d = pd.read_parquet(PYPSA_DIR / f"{year}_{tag}_dispatch.parquet")
    tr = em._inputs(year, "tranches.csv").set_index("id")
    cols = [c for c in d.columns if c.count("|") >= 3]
    base = [c.removesuffix("|above_cap") for c in cols]
    key = [f"{c.split('|')[0]}|{c.split('|')[1]}" for c in cols]
    gen = d[cols]
    co2 = gen * tr.loc[base, "ef_t_per_mwh_el"].to_numpy()
    return gen.T.groupby(key).sum().T, co2.T.groupby(key).sum().T


def be_merit(year: int) -> tuple[pd.DataFrame, pd.Series]:
    """Observed MW per BE merit unit on the model index (missing -> 0, as in the PyPSA inputs) and its g/kWh."""
    units = load_units(year, method="measured")
    merit = units[units["role"] == "merit"].reset_index(drop=True)
    gen = dm.load_unit_generation(year, merit).reindex(_index(year)).fillna(0.0)
    return gen, merit.set_index("unit")["ef_g_per_kwh"]


def observed_hourly(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observed generation (MW) and CO2 at the model rates (t/h) per zone|fuel, model scope only."""
    idx = _index(year)
    fac = em.type_factors(year)
    gen, co2 = {}, {}
    g_be, r_be = be_merit(year)
    gen["BE|gas"] = g_be.sum(axis=1)
    co2["BE|gas"] = (g_be * r_be[g_be.columns].to_numpy()).sum(axis=1) / 1000
    for zone in ZONES:
        if zone == "BE":
            continue
        g = em.zone_generation(zone, year, idx)
        for typ, fuel in TYPE_FUEL.items():
            if typ in g and g[typ].fillna(0).max() > 0:
                gen[f"{zone}|{fuel}"] = g[typ].fillna(0.0)
                co2[f"{zone}|{fuel}"] = g[typ].fillna(0.0) * fac[zone][typ] / 1000
    return pd.DataFrame(gen, index=idx), pd.DataFrame(co2, index=idx)


def option_a_hourly(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Option (a): model MW and t/h of the BE merit units (BE|gas)."""
    res = dm.run_year(year, method="measured")
    rate = res.units.set_index("unit")["ef_g_per_kwh"]
    g = res.dispatch.reindex(_index(year)).fillna(0.0)
    c = (g * rate[g.columns].to_numpy()).sum(axis=1) / 1000
    return pd.DataFrame({"BE|gas": g.sum(axis=1)}), pd.DataFrame({"BE|gas": c})


def observed_all_types(year: int) -> pd.Series:
    """Whole-zone estimate, Mt: every observed ENTSO-E/FUELHH type x empirical_mef factors."""
    s, _ = em.system_series(year)
    return s[list(ZONES)].sum() / 1e6


# ------------------------------------------------------------------ reported
def eutl_power(year: int) -> pd.DataFrame:
    """Verified t per zone, NACE 35.11 (low) and all NACE 35 (high)."""
    with zipfile.ZipFile(EUTL_ZIP) as z:
        inst = pd.read_csv(z.open("installation.csv"), usecols=["id", "country_id", "nace_id"], dtype=str)
        comp = pd.read_csv(z.open("compliance.csv"), usecols=["installation_id", "year", "verified"])
    c = comp[comp["year"] == year].merge(inst, left_on="installation_id", right_on="id")
    nace = c["nace_id"].fillna("")
    out = {}
    for zone, countries in EUTL_COUNTRIES.items():
        m = c["country_id"].isin(countries)
        out[zone] = {"low": c.loc[m & (nace == "35.11"), "verified"].sum(),
                     "high": c.loc[m & nace.str.startswith("35"), "verified"].sum()}
    return pd.DataFrame(out).T


def desnz_gb(year: int) -> dict[str, float]:
    """Mt: UK power stations by fuel (incl. NI) and the GB fossil total (coal + oil + gas - NI)."""
    from price_signals.fuel_prices import read_xlsx_sheet
    rows = read_xlsx_sheet(DESNZ, "1.3")
    hdr = next(r for r in rows if r.get("D") == "1990")
    col = {v: k for k, v in hdr.items()}[str(year)]
    by_cat = {r.get("C"): float(r[col]) for r in rows if str(r.get("C", "")).startswith("Power stations")}
    out = {fuel: by_cat[cat] for fuel, cat in DESNZ_ROWS.items()}
    if NISRA_QUOTE not in re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", NISRA.read_text(errors="ignore"))):
        raise ValueError(f"NISRA bulletin no longer contains: {NISRA_QUOTE!r}")
    out["total_gb"] = sum(out[f] for f in DESNZ_ROWS) - NI_ELEC_MT[year]
    return out


def be_merit_ets(year: int) -> tuple[float, str]:
    """Mt: EU ETS verified emissions of the 10 BE merit units (be_units.csv) and the reference label.

    A unit with a blank ETS value that year (Marcinelle 2023) gets its generation x its other year's
    measured rate, the same fallback as price_signals.units, so the scope stays the 10 units.
    """
    u = pd.read_csv(Path(__file__).with_name("be_units.csv"))
    u = u[u["role"] == "merit"]
    other = 2022 if year == 2023 else 2023
    blank = u[f"ets_t_{year}"].isna()
    fill = u[f"gen_mwh_{year}"] * u[f"ets_t_{other}"] / u[f"gen_mwh_{other}"]
    total = u[f"ets_t_{year}"].where(~blank, fill).sum() / 1e6
    label = "ETS of the 10 merit units"
    if blank.any():
        label += f" ({', '.join(u.loc[blank, 'unit'])}: ETS {year} blank, {other} rate)"
    return total, label


# ------------------------------------------------------------------ comparison table
def _rows(comparison, year, model, quantity, value: pd.DataFrame, ref: pd.DataFrame, reference) -> list[dict]:
    """value/ref: index = period label, columns = zone|fuel; one row per cell present in `value`."""
    rows = []
    for key in value.columns:
        zone, fuel = key.split("|")
        for period in value.index:
            v = float(value.at[period, key])
            r = float(ref.at[period, key]) if key in ref.columns else 0.0
            rows.append(row(comparison, year, model, zone, fuel, period, quantity, v, reference, r))
    return rows


def row(comparison, year, model, zone, fuel, period, quantity, value, reference, ref_value) -> dict:
    diff = value - ref_value
    err = 100 * diff / ref_value if ref_value not in (0, 0.0) and np.isfinite(ref_value) else np.nan
    return {"comparison": comparison, "year": year, "model": model, "zone": zone, "fuel": fuel,
            "period": period, "quantity": quantity, "value": value, "reference": reference,
            "reference_value": ref_value, "diff": diff, "err_pct": err}


def by_period(hourly: pd.DataFrame, scale: float, year: int) -> pd.DataFrame:
    """Sum per Brussels month + a 'year' row, times `scale`."""
    local = hourly.index.tz_convert(TZ)
    m = hourly.groupby(local.strftime("%Y-%m")).sum() * scale
    m = m[m.index.str.startswith(str(year))]
    m.loc["year"] = hourly.sum() * scale
    return m


def with_zone_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Add a zone|all_fossil column (sum over fuels) per zone."""
    out = df.copy()
    for zone in sorted({c.split("|")[0] for c in df.columns}):
        out[f"{zone}|all_fuels"] = df[[c for c in df.columns if c.startswith(zone + "|")]].sum(axis=1)
    return out


def hourly_frames(year: int) -> tuple[tuple[pd.DataFrame, pd.DataFrame], dict]:
    """(observed MW, observed t/h) and {model: (MW, t/h)}, all per zone|fuel on the model's hourly index."""
    obs = observed_hourly(year)
    models = {name: pypsa_hourly(year, tag) for name, tag in PYPSA_VARIANTS.items()
              if (PYPSA_DIR / f"{year}_{tag}_dispatch.parquet").exists()}
    models["option_a"] = option_a_hourly(year)
    idx = obs[0].index
    models = {m: (g.reindex(idx).fillna(0.0), c.reindex(idx).fillna(0.0)) for m, (g, c) in models.items()}
    return obs, models


def compare_year(year: int, frames=None) -> pd.DataFrame:
    (g_obs, c_obs), models = frames or hourly_frames(year)
    obs_g = with_zone_totals(by_period(g_obs, 1e-6, year))      # MWh -> TWh
    obs_c = with_zone_totals(by_period(c_obs, 1e-6, year))      # t -> Mt
    rows = []
    # 1. model vs observed generation x the same rates (monthly + year, per fuel and zone total)
    for name, (g, c) in models.items():
        mg = with_zone_totals(by_period(g, 1e-6, year))
        mc = with_zone_totals(by_period(c, 1e-6, year))
        rows += _rows("model_vs_obs_gen", year, name, "generation_twh", mg, obs_g, "obs_gen")
        rows += _rows("model_vs_obs_gen", year, name, "co2_mt", mc, obs_c, "obs_gen")
    # 2./3. annual: observed estimates and models vs reported
    eutl = eutl_power(year) / 1e6
    gb = desnz_gb(year)
    all_types = observed_all_types(year)
    ref = {z: {"EUTL NACE 35.11": eutl.at[z, "low"], "EUTL NACE 35 (all)": eutl.at[z, "high"]}
           for z in eutl.index}
    ref["GB"] = {"DESNZ power stations minus NI": gb["total_gb"]}
    be_val, be_label = be_merit_ets(year)
    ref["BE"][be_label] = be_val
    for zone in ZONES:
        for rname, rval in ref[zone].items():
            v_obs = float(obs_c.at["year", f"{zone}|all_fuels"])
            rows.append(row("obs_vs_reported", year, "obs_gen", zone, "all_fuels", "year", "co2_mt",
                            v_obs, rname, rval))
            if not rname.startswith("ETS of the 10 merit units"):
                rows.append(row("obs_vs_reported", year, "obs_all_types", zone, "all_types", "year",
                                "co2_mt", float(all_types[zone]), rname, rval))
            for name, (_, c) in models.items():
                key = f"{zone}|all_fuels"
                mc = with_zone_totals(by_period(c, 1e-6, year))
                if key in mc.columns:
                    rows.append(row("model_vs_reported", year, name, zone, "all_fuels", "year", "co2_mt",
                                    float(mc.at["year", key]), rname, rval))
    # GB per fuel (UK incl. NI: an upper reference for GB)
    for fuel in DESNZ_ROWS:
        key = f"GB|{fuel}"
        rows.append(row("obs_vs_reported", year, "obs_gen", "GB", fuel, "year", "co2_mt",
                        float(obs_c.at["year", key]) if key in obs_c else 0.0, "DESNZ UK incl. NI", gb[fuel]))
        for name, (_, c) in models.items():
            mc = by_period(c, 1e-6, year)
            if key in mc.columns:
                rows.append(row("model_vs_reported", year, name, "GB", fuel, "year", "co2_mt",
                                float(mc.at["year", key]), "DESNZ UK incl. NI", gb[fuel]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ what annual totals hide
def hourly_stats(year: int, frames=None) -> pd.DataFrame:
    """Per model x zone x fuel, hourly series vs observed: generation (MW) and CO2 (t/h).

    bias_pct = annual error, % of observed; mae / nmae_pct = mean absolute hourly error (nmae = % of the
    observed mean); rmse; corr = Pearson correlation of the hourly series (timing). A model can have a
    small bias and a large nmae: the right amount at the wrong hours.
    """
    (g_obs, c_obs), models = frames or hourly_frames(year)
    rows = []
    for m, (g, c) in models.items():
        for qty, mod, obs in (("generation_mw", g, g_obs), ("co2_t_per_h", c, c_obs)):
            mod, obs = with_zone_totals(mod) if qty == "co2_t_per_h" else mod, \
                with_zone_totals(obs) if qty == "co2_t_per_h" else obs
            for key in mod.columns:
                if key not in obs.columns:
                    continue
                zone, fuel = key.split("|")
                x, o = mod[key], obs[key]
                err = x - o
                om = o.mean()
                ok = om > 1e-9
                corr = float(np.corrcoef(x, o)[0, 1]) if x.std() > 0 and o.std() > 0 else np.nan
                rows.append({"year": year, "model": m, "zone": zone, "fuel": fuel, "quantity": qty,
                             "obs_mean": om, "model_mean": x.mean(),
                             "bias_pct": 100 * err.mean() / om if ok else np.nan,
                             "mae": err.abs().mean(), "nmae_pct": 100 * err.abs().mean() / om if ok else np.nan,
                             "rmse": float(np.sqrt((err ** 2).mean())), "corr": corr})
    return pd.DataFrame(rows)


LEVELS = {"net_year": "net, whole year (all fuels)", "fuel_year": "per fuel, whole year",
          "fuel_month": "per fuel, per month", "fuel_hour": "per fuel, per hour"}


def cancellation(year: int, frames=None) -> pd.DataFrame:
    """CO2 error of each model at four aggregation levels, Mt and % of observed (dispatch scope).

    net_year   = |sum over hours and fuels of (model - obs)|           (what an annual total shows)
    fuel_year  = sum over fuels of |annual error of that fuel|           (removes fuel cancellation)
    fuel_month = sum over fuels and Brussels months of |monthly error|   (+ removes seasonal cancellation)
    fuel_hour  = sum over fuels and hours of |hourly error|              (+ removes hour-to-hour cancellation)
    Each level is >= the previous one; the gap between levels is error that the coarser view hides.
    Zones + "5 zones" (all zone|fuel cells of the model together; option (a): BE only).
    """
    (g_obs, c_obs), models = frames or hourly_frames(year)
    month = c_obs.index.tz_convert(TZ).strftime("%Y-%m")
    rows = []
    for m, (_, c) in models.items():
        d = c.sub(c_obs.reindex(columns=c.columns).fillna(0.0), fill_value=0.0)
        groups = {z: [k for k in d.columns if k.startswith(z + "|")] for z in ZONES}
        groups = {z: ks for z, ks in groups.items() if ks}
        if len(groups) > 1:
            groups["5 zones"] = list(d.columns)
        for zone, ks in groups.items():
            dz = d[ks] / 1e6
            obs_total = c_obs.reindex(columns=ks).fillna(0.0).to_numpy().sum() / 1e6
            vals = {"net_year": abs(dz.to_numpy().sum()),
                    "fuel_year": dz.sum().abs().sum(),
                    "fuel_month": dz.groupby(month).sum().abs().to_numpy().sum(),
                    "fuel_hour": dz.abs().to_numpy().sum()}
            for lev, v in vals.items():
                rows.append({"year": year, "model": m, "zone": zone, "level": lev, "error_mt": v,
                             "obs_mt": obs_total, "error_pct_of_obs": 100 * v / obs_total})
    return pd.DataFrame(rows)


def gas_share_monthly(year: int, frames=None) -> pd.DataFrame:
    """Monthly gas share of fossil generation (gas / (gas + hard coal + lignite + oil)) per zone, model and observed."""
    (g_obs, _), models = frames or hourly_frames(year)
    fossil = ("gas", "hard_coal", "lignite", "oil")
    rows = []
    for m, g in [("observed", g_obs)] + [(k, v[0]) for k, v in models.items()]:
        mon = g.groupby(g.index.tz_convert(TZ).strftime("%Y-%m")).sum()
        mon = mon[mon.index.str.startswith(str(year))]
        for zone in ZONES:
            ks = [f"{zone}|{f}" for f in fossil if f"{zone}|{f}" in mon.columns]
            if f"{zone}|gas" not in ks or (m == "option_a" and zone != "BE"):
                continue
            tot = mon[ks].sum(axis=1)
            for period, v in (mon[f"{zone}|gas"] / tot).items():
                rows.append({"year": year, "model": m, "zone": zone, "period": period,
                             "gas_twh": mon.at[period, f"{zone}|gas"] / 1e6, "fossil_twh": tot[period] / 1e6,
                             "gas_share": v})
    return pd.DataFrame(rows)


def duration_curves(year: int, frames=None, fuels=("gas",)) -> pd.DataFrame:
    """Sorted hourly output (duration curve) per zone x fuel, model and observed, at every 0.5 % of hours (MW).

    Shows the shape of hourly dispatch that annual and monthly totals hide, e.g. a model that switches a fleet
    fully off and on (many hours near 0 and at full output) where the real fleet runs steadily.
    """
    (g_obs, _), models = frames or hourly_frames(year)
    q = np.round(np.arange(0, 100.5, 0.5), 1)
    rows = []
    for m, g in [("observed", g_obs)] + [(k, v[0]) for k, v in models.items()]:
        for key in g.columns:
            zone, fuel = key.split("|")
            if fuel not in fuels:
                continue
            v = np.sort(g[key].to_numpy())[::-1]              # descending: hour share on the x axis
            idx = np.minimum((q / 100 * len(v)).astype(int), len(v) - 1)
            rows += [{"year": year, "model": m, "zone": zone, "fuel": fuel, "pct_hours": p, "mw": float(v[i])}
                     for p, i in zip(q, idx)]
    return pd.DataFrame(rows)

"""Data-based (empirical) marginal emission factor of the 5-zone system, to test the TIMING of the
model MEFs (user question 18 Nov: "don't we have the actual emissions per hour?").

No hourly CO2 is measured (EU ETS is annual per plant), so hourly emissions are estimated from
observed generation:
    E_z,t = sum over production types of observed generation (ENTSO-E; GB: Elexon FUELHH) x factor
- dispatchable types (nuclear, gas, hard coal, lignite, oil): the zone's mean tranche rate from the
  PyPSA inputs (tranches.csv, weighted by tranche share; BE = mean of the 10 measured CCGT rates),
  i.e. the SAME per-fuel rates PyPSA uses, so a difference with PyPSA is timing/response, not factors;
- every other type: price_signals.emission_factors.DIRECT_FACTORS (renewables, nuclear 0; biomass and
  waste 0; Other 575; GB fuels mapped with zone_inputs.GB_FUELHH_TYPES, interconnectors left out).

Empirical MEF (Siler-Evans et al. 2012; Hawkes 2010): OLS slope through the origin of the hour-to-hour
change of total 5-zone emissions on the change of the RESIDUAL demand served inside the 5 zones
    R_t = sum_z (load_z,t - boundary_net_import_z,t - fixed_renewable_z,t)   (balance.csv;
          fixed_renewable = wind, solar, run-of-river, GB incl. embedded wind/solar)
per group of hours (Brussels hour of day x season). Residual, not total, demand: a first version on total
demand gave negative MEFs down to -467 g/kWh at midday/afternoon with R^2 ~ 0, because demand and solar
rise together (same artefact as temp_phase3_log.md 5.31, "Δload gave solar 17-21 %"). Belgian load alone
is not used either: neighbouring loads move together, so dE/dL_BE would credit their changes to Belgium.

Limits (stated with the result): one slope per group, not per hour; hourly ENTSO-E generation has gaps
(NL per-type data badly incomplete, temp_phase3_log.md 5.96); factors are per fuel, so part-load and
start-up effects are not in E_t; regression = co-movement, not a controlled +1 MW experiment.
Hours where any zone's estimated emissions fall below 10 % of its median (2-7 h per year, data glitches)
are treated as missing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from price_signals.emission_factors import DIRECT_FACTORS
from price_signals.zone_inputs import DISPATCHABLE, GB_FUELHH_TYPES, entsoe_generation, gb_fuelhh

ROOT = Path(__file__).resolve().parents[1]
ZONES = ("BE", "FR", "NL", "DE_LU", "GB")
TZ = "Europe/Brussels"
GAP_SHARE = 0.1
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def _inputs(year: int, name: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "pypsa_inputs" / str(year) / name, index_col=None if name == "tranches.csv" else 0)
    if name != "tranches.csv":
        df.index = pd.to_datetime(df.index, utc=True)
    return df


def type_factors(year: int) -> dict[str, dict[str, float]]:
    """g/kWh per zone and ENTSO-E type: PyPSA tranche mean for dispatchable types, DIRECT_FACTORS else."""
    tr = _inputs(year, "tranches.csv")
    out = {}
    for zone in ZONES:
        f = dict(DIRECT_FACTORS, Wind=0.0)          # GB FUELHH "WIND" maps to "Wind"
        for typ, g in tr[tr.zone == zone].groupby("entsoe_type"):
            w = g["share"].fillna(1.0).to_numpy()
            f[typ] = float(np.average(g["ef_t_per_mwh_el"], weights=w) * 1000)
        out[zone] = f
    return out


def zone_generation(zone: str, year: int, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Observed hourly generation by ENTSO-E type name (MW)."""
    if zone != "GB":
        return entsoe_generation(zone, year, index)[0]
    gb = gb_fuelhh(year, index)[0]
    gb = gb[[c for c in gb.columns if c in GB_FUELHH_TYPES]]
    return gb.T.groupby(lambda c: GB_FUELHH_TYPES[c]).sum(min_count=1).T


def system_series(year: int) -> tuple[pd.DataFrame, dict]:
    """Hourly t CO2 per zone + total, demand and residual demand served inside the 5 zones (MW); and a report of types
    without a factor (counted as 0)."""
    bal = _inputs(year, "balance.csv")
    idx = bal.index
    fac = type_factors(year)
    em, missing = {}, {}
    for zone in ZONES:
        gen = zone_generation(zone, year, idx)
        miss = [c for c in gen.columns if c not in fac[zone]]
        if miss:
            missing[zone] = miss
        em[zone] = sum(gen[c] * fac[zone].get(c, 0.0) for c in gen.columns) / 1000   # t per hour
    out = pd.DataFrame(em, index=idx)
    # data glitches: a whole zone near zero for an hour (e.g. FR 2023-07-20 07 UTC, GB 2023-06-07)
    # would create fake jumps; such hours (any zone < GAP_SHARE of its median) count as missing
    gap = (out < GAP_SHARE * out.median()).any(axis=1)
    out["gap"] = gap
    out["total_t"] = out[list(ZONES)].sum(axis=1, min_count=len(ZONES)).where(~gap)
    out["demand_mw"] = sum(bal[f"{z}|load"] - bal[f"{z}|boundary_net_import"] for z in ZONES)
    out["residual_mw"] = out["demand_mw"] - sum(bal[f"{z}|fixed_renewable"] for z in ZONES)
    return out, missing


def binned_slope(dy: pd.Series, dx: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Per group: OLS slope through the origin of dy on dx, n, and R^2 (uncentred)."""
    df = pd.DataFrame({"dy": dy, "dx": dx, "g": groups}).dropna()
    rows = []
    for g, d in df.groupby("g"):
        sxx = float((d.dx ** 2).sum())
        b = float((d.dx * d.dy).sum() / sxx) if sxx > 0 else np.nan
        r2 = 1 - float(((d.dy - b * d.dx) ** 2).sum() / (d.dy ** 2).sum()) if (d.dy ** 2).sum() > 0 else np.nan
        rows.append({"group": g, "slope": b, "n": len(d), "r2": r2})
    return pd.DataFrame(rows).set_index("group")


def bins(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(TZ)
    return pd.DataFrame({"season": [SEASONS[m] for m in local.month], "hour": local.hour}, index=index)


def empirical_mef(year: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(MEF per season x hour of day in g/kWh with n and R^2; the hourly system series; missing types)."""
    s, missing = system_series(year)
    b = bins(s.index)
    key = b["season"] + "|" + b["hour"].astype(str).str.zfill(2)
    res = binned_slope(s["total_t"].diff(), s["residual_mw"].diff(), key)
    res["mef_g_per_kwh"] = res.pop("slope") * 1000
    res[["season", "hour"]] = res.index.to_series().str.split("|", expand=True).to_numpy()
    res["hour"] = res["hour"].astype(int)
    return res.reset_index(drop=True), s, missing


def model_profile(mef: pd.Series) -> pd.DataFrame:
    """Mean of an hourly model MEF per season x hour of day (NaN hours left out)."""
    b = bins(mef.index)
    return mef.groupby([b["season"], b["hour"]]).mean().rename("mef").reset_index()

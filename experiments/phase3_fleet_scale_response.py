"""Fleet-scale response of the scoring model (30 Nov, plan A5): the 500k base-load variant on PyPSA be_nom_cong.

    python -u -m experiments.phase3_fleet_scale_response [--dwellings 100000 500000 1000000] [--workers 6]

Replaces the option (a) base-load variant (experiments.phase3_base_load_variant, 13 Nov) for the scoring model.
N electrified dwellings, each of the 500 simulated houses standing for N / 500 (Phase 2 MPC baseline, real price):
    dP_t = N/500 x sum over houses of (grid_kw - appliance_kw), hourly mean, MW
= the dwellings' heat pump + water heater + EV - PV on top of the appliance load the observed grid already contains
(phase3_base_load_variant.fleet_hourly). dP is added to BE demand and the year re-solved per month with
pypsa_model.response(..., anchor="be_nom_cong"): exact 5-zone dCO2 vs the observed base.
Reported per year and N:
- slack hours (shedding or dump changes: dCO2 undefined there; congested borders are fixed at the nominations, so a
  large BE load can only be met inside BE and its coupled neighbours);
- linearity: ratio sum dCO2 / sum (MEF_scoring x dP) on hours where both are defined (MEF = Delta 10 MW scoring run);
- dCO2 per MWh of added load (kg/MWh), share of dCO2 abroad, hours where dP > 0 and dCO2 per MWh deviates from the
  MEF by > 50 %.
Reading (fixed before the runs, temp_phase3_log.md "A5"): linear MEF attribution is fine for Phase 5 screening if the
ratio is within +/-10 % at 500k and slack hours <= 1 %; otherwise the re-solve is the only screening score.
Writes results/phase3/fleet_scale_response_summary.csv and fleet_scale_response_{year}_{N}_hourly.csv.
"""
import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiments.phase3_base_load_variant import N_HOUSES, fleet_hourly
from price_signals import pypsa_model as pm

OUT = pm.ROOT / "results" / "phase3"


def fleet_change(year: int, n_dw: int, index: pd.DatetimeIndex) -> pd.Series:
    f = fleet_hourly(year)
    f.index = pd.to_datetime(f.index, utc=True)
    scale = n_dw / N_HOUSES / 1000.0                     # kW per simulated house -> MW
    return ((f["grid_kw"] - f["appliance_kw"]) * scale).reindex(index).fillna(0.0)


def run(args) -> dict:
    year, n_dw = args
    logging.disable(logging.WARNING)
    t0 = time.time()
    inp = pm.load_inputs(year, "main", "cap7d_soft", 0.99)
    idx = inp["demand"].index
    dp = fleet_change(year, n_dw, idx)
    r = pd.concat([pm.response(inp, h, dp, anchor="be_nom_cong", year=year) for h in pm.months_of(idx)]).sort_index()
    mef = pm.load_mef(year).reindex(r.index)
    r["mef_g_per_kwh"] = mef
    r["lin_dco2_t"] = mef * r["extra_be_mw"] / 1000.0
    r.to_csv(OUT / f"fleet_scale_response_{year}_{n_dw}_hourly.csv", float_format="%.6g")
    ok = r["slack_ok"] & mef.notna()
    pos = ok & (r["extra_be_mw"] > 1.0)
    per_mwh = 1000.0 * r.loc[pos, "d_co2_t"] / r.loc[pos, "extra_be_mw"]          # kg/MWh = g/kWh
    dev = ((per_mwh - mef[pos]).abs() > 0.5 * mef[pos].abs().clip(lower=50.0)).mean()
    abroad = r.loc[ok, [f"d_co2_t_{z}" for z in pm.ZONES if z != "BE"]].sum().sum()
    return {"year": year, "dwellings": n_dw, "hours": len(r), "seconds": round(time.time() - t0),
            "added_twh": dp.sum() / 1e6, "added_mean_mw": dp.mean(), "added_max_mw": dp.max(),
            "added_min_mw": dp.min(),
            "slack_hours": int((~r["slack_ok"]).sum()), "slack_pct": 100 * float((~r["slack_ok"]).mean()),
            "dco2_kt": r.loc[ok, "d_co2_t"].sum() / 1e3, "lin_dco2_kt": r.loc[ok, "lin_dco2_t"].sum() / 1e3,
            "ratio_resolve_over_linear": r.loc[ok, "d_co2_t"].sum() / r.loc[ok, "lin_dco2_t"].sum(),
            "kg_per_mwh_added": 1000 * r.loc[ok, "d_co2_t"].sum() / r.loc[ok, "extra_be_mw"].sum(),
            "abroad_share_pct": 100 * abroad / r.loc[ok, "d_co2_t"].sum(),
            "hours_per_mwh_off_mef_gt50pct_pct": 100 * float(dev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dwellings", type=int, nargs="+", default=[100_000, 500_000, 1_000_000])
    ap.add_argument("--years", type=int, nargs="+", default=[2022, 2023])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    tasks = [(y, n) for y in a.years for n in a.dwellings]
    with ProcessPoolExecutor(min(a.workers, len(tasks))) as ex:
        rows = list(ex.map(run, tasks))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "fleet_scale_response_summary.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.round(3).to_string(index=False))
    m = s[s.dwellings == 500_000]
    ok = (m["ratio_resolve_over_linear"].sub(1).abs() <= 0.10).all() and (m["slack_pct"] <= 1.0).all()
    print("READING (500k, both years: |ratio - 1| <= 10 % and slack <= 1 %):",
          "linear attribution OK for screening" if ok and len(m) == 2 else "re-solve only for screening")


if __name__ == "__main__":
    main()

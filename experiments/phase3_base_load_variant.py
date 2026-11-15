"""Phase 3: base-load variant (PLAN.md Phase 3) + capacity check for the added dwellings' load.

Run from the repo root:  python -u -m experiments.phase3_base_load_variant [--dwellings 500000 ...]
Needs the Phase 2 fleet results (results/fleet/baseline_realistic_{year}/house_{n}_power.parquet).

Scenario of the thesis: N electrified dwellings (default 500k), each simulated house standing for
N / 500 of them. The observed grid already contains these dwellings' ordinary appliance load, so:
- base:      D_t - N/500 x sum over the 500 houses of appliance_kw   (the grid without them)
- scenario:  base + N/500 x sum of grid_kw (offtake - injection, the MPC baseline under the real
             price: appliance + heat pump + water heater + EV - PV)
and the merit-order dispatch (price_signals.dispatch_model.run_year, extra_load_mw) is re-solved.
At N = 500k, N/500 = 1000, so the sum over the houses in kW is the dwellings' load in MW.

Reported per year and N: size of the removed / added load, hours where the base demand on the
merit units drops below 0 (clipped to 0 by the stack: removing the appliance load from the merit
units alone overstates what they would have served), shortage hours (added load above the
available merit capacity: no Belgian CCGT at the margin, MEF NaN), smallest headroom, and how the
MEF changes vs the main run.
Simplifications (stated in temp_phase3_log.md §5.64): the whole removed/added load is assigned to
the merit units (imports and other units held at observed output); the fleet's 15-min load is
averaged per UTC hour; the first Brussels hour of the year (31 Dec 23:00 UTC) has no fleet data
and counts as 0.

Outputs: results/phase3/base_load_variant_{year}_{N}_hourly.csv, results/phase3/base_load_variant_summary.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals.dispatch_model import run_year

FLEET = Path("results/fleet")
OUT = Path("results/phase3")
N_HOUSES = 500


def fleet_hourly(year: int) -> pd.DataFrame:
    """Sum over the 500 houses of appliance_kw and grid_kw, hourly mean, UTC."""
    run = FLEET / f"baseline_realistic_{year}"
    tot = None
    for n in range(N_HOUSES):
        p = pd.read_parquet(run / f"house_{n}_power.parquet", columns=["appliance_kw", "grid_kw"])
        tot = p if tot is None else tot.add(p, fill_value=0.0)
    return tot.resample("1h").mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dwellings", type=int, nargs="+", default=[500_000])
    ap.add_argument("--years", type=int, nargs="+", default=[2022, 2023])
    args = ap.parse_args()
    rows = []
    for year in args.years:
        fleet = fleet_hourly(year)
        main_run = run_year(year).hourly
        for n_dw in args.dwellings:
            scale = n_dw / N_HOUSES / 1000.0                    # kW per simulated house -> MW
            appl = fleet["appliance_kw"] * scale
            net = fleet["grid_kw"] * scale
            base = run_year(year, extra_load_mw=-appl).hourly
            scen = run_year(year, extra_load_mw=net - appl).hourly
            idx = main_run.index
            a, d = appl.reindex(idx).fillna(0.0), (net - appl).reindex(idx).fillna(0.0)
            h = pd.DataFrame({
                "demand_main_mw": main_run["demand_mw"], "available_mw": main_run["available_mw"],
                "appliance_removed_mw": a, "fleet_net_added_mw": net.reindex(idx).fillna(0.0),
                "demand_base_mw": base["demand_mw"], "demand_scenario_mw": scen["demand_mw"],
                "mef_main": main_run["mef_g_per_kwh"], "mef_base": base["mef_g_per_kwh"],
                "mef_scenario": scen["mef_g_per_kwh"],
                "marginal_main": main_run["marginal_unit"], "marginal_scenario": scen["marginal_unit"],
                "shortage_scenario": scen["shortage"],
                "headroom_scenario_mw": scen["available_mw"] - scen["demand_mw"],
            })
            h.to_csv(OUT / f"base_load_variant_{year}_{n_dw}_hourly.csv")
            r = {
                "year": year, "dwellings": n_dw, "hours": len(h),
                "appliance_removed_twh": a.sum() / 1e6, "appliance_removed_mean_mw": a.mean(),
                "appliance_removed_max_mw": a.max(),
                "fleet_net_added_twh": h["fleet_net_added_mw"].sum() / 1e6,
                "fleet_net_added_mean_mw": h["fleet_net_added_mw"].mean(),
                "fleet_net_added_max_mw": h["fleet_net_added_mw"].max(),
                "net_change_mean_mw": d.mean(), "net_change_max_mw": d.max(),
                "demand_main_mean_mw": h["demand_main_mw"].mean(),
                "hours_base_demand_below_0": int((h["demand_base_mw"] < 0).sum()),
                "shortage_hours_main": int(main_run["shortage"].sum()),
                "shortage_hours_scenario": int(h["shortage_scenario"].sum()),
                "min_headroom_scenario_mw": h["headroom_scenario_mw"].min(),
                "hours_headroom_below_500mw": int((h["headroom_scenario_mw"] < 500).sum()),
                "mef_main_mean": h["mef_main"].mean(), "mef_base_mean": h["mef_base"].mean(),
                "mef_scenario_mean": h["mef_scenario"].mean(),
                "hours_marginal_unit_changed_pct": 100 * (h["marginal_main"] != h["marginal_scenario"]).mean(),
                "mef_scenario_minus_main_mean_abs": (h["mef_scenario"] - h["mef_main"]).abs().mean(),
                "spearman_mef_scenario_vs_main": h[["mef_scenario", "mef_main"]].corr("spearman").iloc[0, 1],
            }
            rows.append(r)
            print(pd.Series(r).round(3).to_string(), "\n")
    s = pd.DataFrame(rows)
    path = OUT / "base_load_variant_summary.csv"
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.set_index(["year", "dwellings"]).index.isin(s.set_index(["year", "dwellings"]).index)]
        s = pd.concat([old, s]).sort_values(["year", "dwellings"])
    s.to_csv(path, index=False)


if __name__ == "__main__":
    main()

"""Consistency check (PLAN.md Phase 3 (c), validation 7): with all links fixed at the
observed flows, the PyPSA model must reproduce option (a)'s Belgian merit dispatch and MEF.

    python -u -m experiments.phase3_pypsa_vs_option_a 2022

Runs the PyPSA model with fix_links=True and a tiny perturbation (0.1 MW, so the
"next MW" of option (a) and the PyPSA difference coincide), and option (a)
(dispatch_model.run_year). Prints the share of hours where the two MEFs agree within
0.5 g/kWh, the largest differences, and the dispatch MAE per merit unit. Writes
results/phase3/pypsa/{year}_vs_option_a.csv.
Expected differences: hours where option (a) has a shortage (MEF NaN) vs PyPSA shedding
(also NaN), and ties broken differently (noise vs rate order) between units with equal rates.
"""
import sys
from pathlib import Path

import pandas as pd

from price_signals import dispatch_model as dm
from price_signals import pypsa_model as pm

ROOT = Path(__file__).resolve().parents[1]


def main(year: int):
    a = dm.run_year(year)
    r = pm.run_year(year, delta_mw=0.1, fix_links=True)
    df = pd.DataFrame({"mef_option_a": a.hourly["mef_g_per_kwh"], "mef_pypsa": r.hourly["mef_g_per_kwh"],
                       "marginal_option_a": a.hourly["marginal_unit"],
                       "marginal_pypsa": r.hourly["marginal_tranche"].str.replace("BE|gas|unit|", "", regex=False)})
    both = df.dropna(subset=["mef_option_a", "mef_pypsa"])
    diff = (both["mef_pypsa"] - both["mef_option_a"]).abs()
    print(f"{year}: hours with both MEFs {len(both)} / {len(df)}; NaN option (a) {int(df.mef_option_a.isna().sum())}, "
          f"NaN PyPSA {int(df.mef_pypsa.isna().sum())}")
    print(f"MEF agree within 0.5 g/kWh: {100 * (diff <= 0.5).mean():.2f} % of hours; max |diff| {diff.max():.1f}")
    print(f"same marginal unit: {100 * (both.marginal_option_a == both.marginal_pypsa).mean():.2f} %")
    print("largest differences:\n", both.assign(diff=diff).sort_values("diff", ascending=False).head(10).to_string())
    units = [c for c in r.dispatch if c.startswith("BE|gas|unit|")]
    mae = {u.split("|")[-1]: round(float((r.dispatch[u] - a.dispatch[u.split("|")[-1]]).abs().mean()), 2) for u in units}
    print("dispatch MAE per merit unit (MW):", mae)
    out = ROOT / "results" / "phase3" / "pypsa"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{year}_vs_option_a.csv")
    print(f"saved results/phase3/pypsa/{year}_vs_option_a.csv")


if __name__ == "__main__":
    main(int(sys.argv[1]))

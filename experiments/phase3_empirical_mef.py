"""Phase 3: data-based (empirical) 5-zone MEF by season x hour of day vs the model MEFs
(option (a) and the PyPSA cap7d_soft / main runs). Method and limits: price_signals.empirical_mef.

Run from the repo root:  python -m experiments.phase3_empirical_mef

Outputs:
- results/phase3/empirical_mef_profiles.csv  year, season, hour, empirical MEF (+ n, R^2), and the mean
  option (a) / PyPSA MEF of the same hours (g/kWh)
- results/phase3/empirical_mef_summary.csv   per year and model: Spearman and Pearson of the model
  profile with the empirical profile (96 groups), the same within each season over the 24 hours
  (median), and the mean levels
Figure: python -m visualization_scripts.phase3_empirical_mef
"""
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals.empirical_mef import empirical_mef, model_profile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3"
PYPSA = {"pypsa_soft": "cap7d_soft", "pypsa_main": "main"}


def _read(path: Path) -> pd.Series:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df["mef_g_per_kwh"]


def main():
    profiles, summary = [], []
    for year in (2022, 2023):
        emp, series, missing = empirical_mef(year)
        if missing:
            print(f"{year}: types without a factor (counted as 0): {missing}")
        print(f"{year}: hourly system series {series['total_t'].notna().sum()} h with all 5 zones; "
              f"mean emissions {series['total_t'].mean():.0f} t/h, demand {series['demand_mw'].mean():.0f} MW")
        p = emp.set_index(["season", "hour"])
        models = {"option_a": _read(OUT / f"grid_signals_{year}_hourly.csv")}
        for name, v in PYPSA.items():
            f = OUT / "pypsa" / f"{year}_d10_floor_cost-main_pmax-{v}_link-0.99_hourly.csv"
            if f.exists():
                models[name] = _read(f)
        for name, s in models.items():
            p[name] = model_profile(s).set_index(["season", "hour"])["mef"]
        p = p.reset_index().assign(year=year)
        profiles.append(p)
        for name in models:
            ok = p[["mef_g_per_kwh", name]].dropna()
            within = [g["mef_g_per_kwh"].corr(g[name], method="spearman") for _, g in ok.join(p["season"]).groupby("season")]
            summary.append({
                "year": year, "model": name, "groups": len(ok),
                "spearman_96": ok["mef_g_per_kwh"].corr(ok[name], method="spearman"),
                "pearson_96": ok["mef_g_per_kwh"].corr(ok[name]),
                "spearman_hour_of_day_median_over_seasons": float(np.nanmedian(within)),
                "mean_empirical": ok["mef_g_per_kwh"].mean(), "mean_model": ok[name].mean(),
            })
    prof = pd.concat(profiles, ignore_index=True)
    prof = prof[["year", "season", "hour", "mef_g_per_kwh", "n", "r2"] + [c for c in ("option_a", *PYPSA) if c in prof]]
    prof.to_csv(OUT / "empirical_mef_profiles.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(OUT / "empirical_mef_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ.round(2).to_string(index=False))
        print(prof.groupby(["year", "season"])[["mef_g_per_kwh", "r2"]].median().round(2))
    print(f"saved {OUT / 'empirical_mef_profiles.csv'}, {OUT / 'empirical_mef_summary.csv'}")


if __name__ == "__main__":
    main()

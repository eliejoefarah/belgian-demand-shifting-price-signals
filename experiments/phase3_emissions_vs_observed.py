"""Item 4 (Julian 19 Nov): model CO2 vs observed, per model x zone x fuel x month, and vs reported totals.

    python -u -m experiments.phase3_emissions_vs_observed [--years 2022 2023]

Reads the saved PyPSA runs (results/phase3/pypsa/, cap7d_soft and main) and runs option (a) (seconds).
Writes results/phase3/emissions_vs_observed.csv and _hourly_stats / _cancellation / _gas_share / _duration.csv (see price_signals/emissions_vs_observed.py for the
definitions) and prints the annual summary.
"""
import argparse
from pathlib import Path

import pandas as pd

from price_signals.emissions_vs_observed import cancellation, compare_year, duration_curves, gas_share_monthly, hourly_frames, hourly_stats

RES = Path(__file__).resolve().parents[1] / "results" / "phase3"
OUT = RES / "emissions_vs_observed.csv"
EXTRA = {"hourly_stats": hourly_stats, "cancellation": cancellation, "gas_share": gas_share_monthly,
         "duration": duration_curves}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2022, 2023])
    a = ap.parse_args()
    parts, extra = [], {k: [] for k in EXTRA}
    for y in a.years:
        frames = hourly_frames(y)
        parts.append(compare_year(y, frames))
        for k, f in EXTRA.items():
            extra[k].append(f(y, frames))
    df = pd.concat(parts, ignore_index=True)
    for k, v in extra.items():
        pd.concat(v, ignore_index=True).to_csv(RES / f"emissions_vs_observed_{k}.csv", index=False, float_format="%.6g")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.6g")
    pd.set_option("display.width", 200, "display.max_rows", 500)
    yr = df[(df["period"] == "year") & (df["quantity"] == "co2_mt")]
    print("\n1. model vs observed generation x same rates, Mt CO2 (year):")
    t = yr[(yr["comparison"] == "model_vs_obs_gen")]
    print(t.pivot_table(index=["zone", "fuel"], columns=["year", "model"], values="diff").round(2))
    print("\n   observed generation x rates, Mt:")
    print(t[t["model"] == "pypsa_main"].pivot_table(index=["zone", "fuel"], columns="year",
                                                     values="reference_value").round(2))
    print("\n2./3. vs reported (zone totals), Mt and err %:")
    r = yr[yr["comparison"].isin(["obs_vs_reported", "model_vs_reported"])]
    print(r.pivot_table(index=["zone", "fuel", "reference"], columns=["year", "model"],
                        values="err_pct").round(1))
    c = pd.read_csv(RES / "emissions_vs_observed_cancellation.csv")
    print("\n4. CO2 error at four aggregation levels, % of observed:")
    print(c.pivot_table(index=["zone", "model"], columns=["year", "level"], values="error_pct_of_obs")
          .reindex(columns=["net_year", "fuel_year", "fuel_month", "fuel_hour"], level=1).round(1))
    print(f"\nsaved {OUT} ({len(df)} rows) + emissions_vs_observed_{{{','.join(EXTRA)}}}.csv")


if __name__ == "__main__":
    main()

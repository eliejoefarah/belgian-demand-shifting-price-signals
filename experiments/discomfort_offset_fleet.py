"""Fleet discomfort: Julian's KPI as coded vs the band of eq. (7.21), recomputed from the saved runs.

    python -m experiments.discomfort_offset_fleet

Reads results/fleet/baseline_realistic_{2022,2023}/house_{n}_attributes.parquet (no simulation).
The attributes are logged by simugrid's Microgrid.log after every step and stamped datetime + Δt
(simugrid microgrid.py:150). So row i = end of step [t, t+Δt] holds:
  EnergyPlus_0.zn0_temp     T(t+Δt), the reading returned by set_setpoints during the step
  EnergyPlus_0.cur_t_low/up band of step t (EnergyPlus.power_consequences -> get_comfort_range() at t)
Row 0 is the value at registration (initial 21 °C, default band [5, 40]); it is never scored.

Per step (rows i-1 -> i), with Julian's discomfort_calc formula (vectorised here):
  as coded  band of row i-1 = band of step t - Δt  (custom_classes.py:88, get_comfort_dt(prev_step))
  eq. 7.21  band of row i   = band of step t
The first step is skipped in both, as in calculate_kpi (prev_temp is None on the first call).

Check: "as coded" must reproduce the discomfort KPI stored in house_{n}.json for every house.
If it does, the recomputation reads the data the way the KPI did, and the eq. 7.21 column is the
same formula with only the band row changed.
Output: results/discomfort_offset/fleet_{year}.csv + printed summary.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def discomfort_vec(low, up, a, b, h):
    """custom_classes.discomfort_calc, vectorised: band [low, up], temps a -> b, step h hours."""
    with np.errstate(divide="ignore", invalid="ignore"):
        to_low = (a < low) | (b < low)
        to_high = (a > up) | (b > up)
        lo_both = np.abs(a - b) * h / 2 + (low - np.maximum(a, b)) * h
        lo_a = (low - a) * (h * (low - a) / (b - a)) / 2
        lo_b = (low - b) * (h * (low - b) / (a - b)) / 2
        d_low = np.where((a < low) & (b < low), lo_both, np.where(a < low, lo_a, lo_b))
        hi_both = np.abs(a - b) * h / 2 + (np.minimum(a, b) - up) * h
        hi_a = (a - up) * (h * (a - up) / (a - b)) / 2
        hi_b = (b - up) * (h * (b - up) / (b - a)) / 2
        d_high = np.where((a > up) & (b > up), hi_both, np.where(a > up, hi_a, hi_b))
    return np.where(to_low, d_low, np.where(to_high, d_high, 0.0))


def house(run_dir, n):
    at = pd.read_parquet(run_dir / f"house_{n}_attributes.parquet")
    if "EnergyPlus_0.zn0_temp" not in at:  # no heated building in this house
        return None
    kpi = json.load(open(run_dir / f"house_{n}.json"))["kpis"]["discomfort"]
    T = at["EnergyPlus_0.zn0_temp"].to_numpy()
    lo, up = at["EnergyPlus_0.cur_t_low"].to_numpy(), at["EnergyPlus_0.cur_t_up"].to_numpy()
    a, b = T[1:-1], T[2:]  # steps from row 1 -> 2 on (first step skipped, as in calculate_kpi)
    coded = discomfort_vec(lo[1:-1], up[1:-1], a, b, 0.25)
    eq = discomfort_vec(lo[2:], up[2:], a, b, 0.25)
    # where the two differ: steps right after a band change
    changed = (lo[2:] != lo[1:-1]) | (up[2:] != up[1:-1])
    return {"house": n, "kpi_json": kpi, "as_coded": coded.sum(), "eq_7_21": eq.sum(),
            "as_coded_on_band_change": coded[changed].sum(), "eq_on_band_change": eq[changed].sum(),
            "n_band_changes": int(changed.sum())}


def main():
    out = ROOT / "results" / "discomfort_offset"
    out.mkdir(parents=True, exist_ok=True)
    for year in (2022, 2023):
        run_dir = ROOT / "results" / "fleet" / f"baseline_realistic_{year}"
        houses = sorted(int(p.name.split("_")[1]) for p in run_dir.glob("house_*_attributes.parquet"))
        df = pd.DataFrame([r for n in houses if (r := house(run_dir, n)) is not None])
        df["check_abs_diff"] = (df.as_coded - df.kpi_json).abs()
        df.to_csv(out / f"fleet_{year}.csv", index=False)
        heated = df[df.kpi_json > 0]
        print(f"{year}: {len(df)} heated houses (EnergyPlus building), {len(heated)} with KPI > 0")
        print(f"  check, as coded vs KPI in json: max |diff| {df.check_abs_diff.max():.2e} Kh")
        for col in ("kpi_json", "as_coded", "eq_7_21"):
            s = df[col]
            print(f"  {col:9} mean {s.mean():6.2f}  median {s.median():6.2f}  max {s.max():6.1f} Kh")
        print(f"  share of 'as coded' booked on band-change steps: "
              f"{df.as_coded_on_band_change.sum() / df.as_coded.sum():.1%}")
        print(f"  saved {out / f'fleet_{year}.csv'}")


if __name__ == "__main__":
    main()

"""Which temperatures does the discomfort KPI see? A real EnergyPlus run, logged at every call.

    python -u -m experiments.kpi_timing_check [--house 0] [--days 2]

Question (temp_phase5_log.md §3, 27 Nov): when simugrid calls DayAheadEngie.calculate_kpi
with utc_datetime = t, are prev_temp / cur_temp the temperatures at t and t+Δt (then the
band of eq. (7.21) is the band at t) or at t-Δt and t (then prev_step = t-Δt would be right)?

Logged per 15-min step, without changing any behaviour:
- set_setpoints: simugrid clock, heating setpoint sent (after the comfort clamp), band at
  that clock, and the EnergyPlus observation returned by that same call (its own datetime
  and the zone temperature). EnergyPlus applies the setpoint at the start of its zone
  timestep (calling point 6) and observes at the end (calling point 15).
- calculate_kpi: simugrid clock, prev_temp, cur_temp.
Output: results/kpi_timing_check/house_{n}.csv, plus a printout of the steps around the
first rise of the band (people come home).
"""
import argparse
from pathlib import Path

import pandas as pd
from belgian_dwellings.simulation.custom_classes import DayAheadEngie
from simugrid.assets.energyplus import EnergyPlus

from fleet_harness.mpc_runner import run_isolated

ROOT = Path(__file__).resolve().parents[1]
LOG = {"sp": [], "kpi": []}


def _patch():
    orig_set, orig_kpi = EnergyPlus.set_setpoints, DayAheadEngie.calculate_kpi

    def set_setpoints(self, setpoints):
        mg = self.parent_node.microgrid
        orig_set(self, setpoints)
        r = self._saved_readings
        LOG["sp"].append({"utc": mg.utc_datetime, "heat_sp": setpoints["zn0_heating_sp"],
                          "band_low_at_utc": self.get_comfort_dt(mg.utc_datetime)[0],
                          "eplus_datetime": r["datetime"], "eplus_temp": r["indoor_temp_C"]})

    def calculate_kpi(self):
        mg = self.microgrid
        before = self.prev_temp
        orig_kpi(self)
        for a in mg.assets:
            if isinstance(a, EnergyPlus):
                LOG["kpi"].append({"utc": mg.utc_datetime, "kpi_prev_temp": before,
                                   "kpi_cur_temp": a._saved_readings["indoor_temp_C"],
                                   "discomfort_total": self.KPIs["discomfort"]})

    EnergyPlus.set_setpoints, DayAheadEngie.calculate_kpi = set_setpoints, calculate_kpi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--house", type=int, default=0)
    ap.add_argument("--days", type=int, default=2)
    a = ap.parse_args()
    _patch()
    run_isolated(a.house, mode="realistic", days=a.days, year=2023)
    sp = pd.DataFrame(LOG["sp"])
    sp = sp[sp["utc"].notna()].drop_duplicates("utc", keep="last")  # setpoints sent during the steps
    df = sp.merge(pd.DataFrame(LOG["kpi"]), on="utc", how="outer").sort_values("utc")
    out = ROOT / "results" / "kpi_timing_check"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"house_{a.house}.csv", index=False)
    print(f"saved {out / f'house_{a.house}.csv'} ({len(df)} steps)")
    print(f"setpoint calls: {len(LOG['sp'])}, KPI calls: {len(LOG['kpi'])}")
    rise = df.index[df["band_low_at_utc"].diff() > 1][:1]
    if len(rise):
        i = df.index.get_loc(rise[0])
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(df.iloc[max(i - 3, 0): i + 4].to_string(index=False))


if __name__ == "__main__":
    main()

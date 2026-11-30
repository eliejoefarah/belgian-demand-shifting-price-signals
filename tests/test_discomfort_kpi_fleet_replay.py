"""Real fleet houses replayed through Julian's calculate_kpi: as coded vs prev_step -> utc_datetime.

Julian's code is not edited. Saved full-year runs (results/fleet/baseline_realistic_{year}/) are
replayed step by step through the real `DayAheadEngie.calculate_kpi`, the way simugrid calls it
(utc_datetime = step start t, reading = temperature at t+Δt):
- `ReplayHouse` answers get_comfort_dt(dt) with the band logged for the step that starts at dt.
  Line 88 asks for dt = prev_step, so this is Julian's KPI as it ran.
- `FixedReplayHouse` overrides get_comfort_dt to ignore the argument and look the band up at
  the microgrid's utc_datetime. That is the same as replacing `prev_step` with `utc_datetime`
  on custom_classes.py:88; get_comfort_dt is called nowhere else in calculate_kpi.

Saved data (simugrid stamps attributes at step end, microgrid.py:150): the row stamped t+Δt holds
T(t+Δt) and the band of step t (cur_t_low/up = get_comfort_range() at t). The row at the start
time is the initial state.

Checks per house-year:
- as coded == the discomfort KPI stored in house_{n}.json (the replay is faithful);
- fixed == PhD eq. (7.21) computed directly: discomfort_calc(band of step t, T(t), T(t+Δt)).

Needs the fleet results (gitignored): skipped if they are missing.
Run:  python tests/test_discomfort_kpi_fleet_replay.py [--houses 0 422 ...]   (prints the table)
      python -m pytest tests/test_discomfort_kpi_fleet_replay.py -s
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from belgian_dwellings.simulation.custom_classes import DayAheadEngie, discomfort_calc
from simugrid.assets.energyplus import EnergyPlus

ROOT = Path(__file__).resolve().parents[1]
YEARS = (2022, 2023)
HOUSES = (0, 100, 250, 422)  # 422 = the largest KPI in the fleet


def load(year, house):
    run_dir = ROOT / "results" / "fleet" / f"baseline_realistic_{year}"
    at = pd.read_parquet(run_dir / f"house_{house}_attributes.parquet")
    kpi = json.load(open(run_dir / f"house_{house}.json"))
    return at, kpi["kpis"]["discomfort"], pd.Timedelta(hours=kpi["time_step_h"]).to_pytimedelta()


class ReplayHouse(EnergyPlus):
    """A saved run: get_comfort_dt(dt) = band logged for the step that starts at dt."""

    def __init__(self, attributes, step, clock):
        self._saved_readings = None
        self.step, self.clock = step, clock
        self.temp = attributes["EnergyPlus_0.zn0_temp"]
        self.band = {ts - step: [lo, up] for ts, lo, up in zip(
            attributes.index, attributes["EnergyPlus_0.cur_t_low"], attributes["EnergyPlus_0.cur_t_up"])}

    def get_comfort_dt(self, dt, mode="approximated", cached=True):
        return self.band[dt]


class FixedReplayHouse(ReplayHouse):
    """Override: whatever line 88 passes, use the band at utc_datetime (prev_step -> utc_datetime)."""

    def get_comfort_dt(self, dt, mode="approximated", cached=True):
        return super().get_comfort_dt(self.clock.utc_datetime, mode, cached)


def replay(house_cls, attributes, step):
    """Julian's calculate_kpi over the whole saved year; returns the discomfort KPI, Kh."""
    clock = SimpleNamespace(time_step=step, utc_datetime=None)
    house = house_cls(attributes, step, clock)
    clock.assets = [house]
    kpi = DayAheadEngie()
    kpi.microgrid = clock
    for t in attributes.index[:-1]:  # step [t, t+Δt]
        house._saved_readings = {"indoor_temp_C": house.temp[t + step]}
        clock.utc_datetime = t  # clock not advanced yet, as in simugrid
        kpi.calculate_kpi()
    return kpi.KPIs["discomfort"]


def eq_7_21(attributes, step):
    """PhD eq. (7.21) directly: each step against the band of that step (first step skipped, as the KPI)."""
    T = attributes["EnergyPlus_0.zn0_temp"].to_numpy()
    lo, up = attributes["EnergyPlus_0.cur_t_low"].to_numpy(), attributes["EnergyPlus_0.cur_t_up"].to_numpy()
    return sum(discomfort_calc([lo[i], up[i]], T[i - 1], T[i], step) for i in range(2, len(T)))


def run(houses=HOUSES, years=YEARS):
    rows = []
    for year in years:
        for n in houses:
            at, kpi_json, step = load(year, n)
            rows.append({"year": year, "house": n, "kpi_json": kpi_json,
                         "as_coded": replay(ReplayHouse, at, step),
                         "fixed": replay(FixedReplayHouse, at, step), "eq_7_21": eq_7_21(at, step)})
    return pd.DataFrame(rows)


def show(df):
    print()
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()


def test_fleet_replay():
    if not (ROOT / "results" / "fleet" / "baseline_realistic_2023").exists():
        pytest.skip("fleet results not present (gitignored)")
    df = run()
    show(df)
    assert (df.as_coded - df.kpi_json).abs().max() < 1e-9  # replay = the KPI as it ran
    assert (df.fixed - df.eq_7_21).abs().max() < 1e-9  # prev_step -> utc_datetime = eq. (7.21)
    assert (df.fixed < df.as_coded).all()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--houses", type=int, nargs="+", default=list(HOUSES))
    show(run(ap.parse_args().houses))

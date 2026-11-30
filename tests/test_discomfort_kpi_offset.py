"""Julian's discomfort KPI is not zero where his PhD eq. (7.21) gives zero.

Trivial case, one house, 15-min steps. People leave at 08:00:
- step 07:45-08:00, people home: the house is held at the lower bound of the
  occupied band, 19.2 -> 19.2 °C;
- step 08:00-08:15, people gone: the band is the absent band [5, 40] °C, the
  heating stops and the house cools 19.2 -> 18.2 °C.
The bands come from simugrid's own `EnergyPlus.calc_comfort_range`
(occupied at a reference outdoor temperature of 5 °C = [19.2, 24.2] °C).

PhD eq. (7.21) (J. Ruddick, PhD thesis, p. 121): the step from t to t+1 is
scored against T_t^low, the lower bound "at time step t". For the 08:00 step
that is the absent bound 5 °C, and 18.2 °C is far above it: 0 Kh. Nobody is
home, so 0 is also the right answer.

`DayAheadEngie.calculate_kpi` (paper repo, custom_classes.py:82-94) is called
here exactly as simugrid calls it: once per step, after EnergyPlus has
simulated the step and before the clock moves on
(simugrid Microgrid.simulate_after_action: reward_simulate() -> calculate_kpi(),
then incr_time_and_environment()). So during the call utc_datetime = t, the
reading is T(t+1) and self.prev_temp is T(t). The KPI then takes the band at
prev_step = t - Δt, i.e. the occupied band of 07:45, and books 0.125 Kh.

The "eq. (7.21)" column uses Julian's own `discomfort_calc` with the band of
step t, so the two columns differ only in which band is passed.

Run:  python tests/test_discomfort_kpi_offset.py      (prints the table)
      python -m pytest tests/test_discomfort_kpi_offset.py -s
"""

import datetime
from types import SimpleNamespace

import pytz
from belgian_dwellings.simulation.custom_classes import DayAheadEngie, discomfort_calc
from simugrid.assets.energyplus import EnergyPlus

STEP = datetime.timedelta(minutes=15)
LEAVE = datetime.datetime(2023, 2, 22, 8, 0, tzinfo=pytz.utc)  # 08:00
OCCUPIED = EnergyPlus.calc_comfort_range(5.0, "at home")  # [19.2, 24.2]
ABSENT = EnergyPlus.calc_comfort_range(5.0, "absent")  # [5, 40]

# Indoor temperature at the end of each step (EnergyPlus output), °C.
T = {
    LEAVE - STEP: OCCUPIED[0],  # 07:45, held at the lower bound
    LEAVE: OCCUPIED[0],  # 08:00, people leave, heating stops
    LEAVE + STEP: OCCUPIED[0] - 1.0,  # 08:15, house cooled by 1 K
}


class House(EnergyPlus):
    """What calculate_kpi reads from an EnergyPlus asset."""

    def __init__(self):
        self._saved_readings = None

    def get_comfort_dt(self, dt, mode="approximated", cached=True):
        return OCCUPIED if dt < LEAVE else ABSENT


def run():
    house = House()
    kpi = DayAheadEngie()
    kpi.microgrid = SimpleNamespace(time_step=STEP, utc_datetime=None,
                                    assets=[house])
    rows = []
    for t in (LEAVE - 2 * STEP, LEAVE - STEP, LEAVE):  # 07:30 to 08:00
        # EnergyPlus has simulated [t, t+Δt]; the clock is still at t
        house._saved_readings = {"indoor_temp_C": T[t + STEP]}
        kpi.microgrid.utc_datetime = t
        before = kpi.KPIs["discomfort"]
        kpi.calculate_kpi()  # the first call only stores T(t+Δt)
        if t in T:
            band = house.get_comfort_dt(t)  # eq. (7.21): band of step t
            eq = discomfort_calc(band, T[t], T[t + STEP], STEP)
            rows.append((t, T[t], T[t + STEP], band,
                         house.get_comfort_dt(t - STEP),  # what the KPI used
                         kpi.KPIs["discomfort"] - before, eq))
    return rows


def show(rows):
    fmt = lambda b: f"[{b[0]:.1f}, {b[1]:.1f}]"
    print(f"\n{'step':13} {'indoor °C':14} {'band of step t':16} {'band the KPI uses':19} "
          f"{'KPI':>9} {'eq. (7.21)':>11}")
    for t, t0, t1, band, band_kpi, k, e in rows:
        step = f"{t:%H:%M}-{t + STEP:%H:%M}"
        print(f"{step:13} {t0:.1f} -> {t1:.1f}   {fmt(band):16} {fmt(band_kpi):19} "
              f"{k:6.3f} Kh {e:8.3f} Kh")
    print(f"{'total':65} {sum(r[5] for r in rows):6.3f} Kh {sum(r[6] for r in rows):8.3f} Kh\n")


def test_kpi_books_discomfort_where_eq_7_21_gives_zero():
    rows = run()
    show(rows)
    (_, *_, k_home, e_home), (_, *_, k_left, e_left) = rows
    assert k_home == 0 and e_home == 0  # band unchanged: both agree
    assert e_left == 0  # eq. (7.21): nobody home, 18.2 °C inside [5, 40]
    assert abs(k_left - 0.125) < 1e-9  # KPI: 1 K below the old band for 15 min, triangle = 0.125 Kh


if __name__ == "__main__":
    show(run())

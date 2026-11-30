"""Which band lookup makes Julian's discomfort KPI equal to PhD eq. (7.21)?

Follow-up to tests/test_discomfort_kpi_offset.py. One fake house, 15-min steps:
people leave at 08:00 and come back at 09:00. While they are away, the heating
stops and the house cools from 19.2 to 17.2 °C. From 09:00 it heats back to 19.2 °C,
which takes two steps, so the people who come home are really cold for 30 min.

`DayAheadEngie.calculate_kpi` (custom_classes.py:83-94) runs exactly as simugrid
calls it: utc_datetime = t (the step start), reading = T(t+Δt). Its line 88 asks
for the band at prev_step = t - Δt. Three versions of that one argument:
  as coded    get_comfort_dt(prev_step)              band of step t - Δt
  fix         get_comfort_dt(utc_datetime)           band of step t (= get_comfort_range())
  t + Δt      get_comfort_dt(utc_datetime + Δt)      band of step t + Δt
Julian's code is not edited. The fake house moves the time it is asked about by
the difference instead, which gives the same result as editing that one argument.

Eq. (7.21) column: Julian's `discomfort_calc` with the band of step t, the band
simugrid clamps the setpoints to during the step (HouseManager.simulate_step ->
get_comfort_range() at utc_datetime = t).

Result: only the fix gives eq. (7.21) on every step.
- As coded, the KPI books discomfort just after people leave and misses most of the
  real cold after they come back.
- With t + Δt, the KPI books discomfort in the last step before people come back,
  while the house is still empty.

Run:  python tests/test_discomfort_kpi_fix.py      (prints the table)
      python -m pytest tests/test_discomfort_kpi_fix.py -s
"""

import datetime
from types import SimpleNamespace

import pytz
from belgian_dwellings.simulation.custom_classes import DayAheadEngie, discomfort_calc
from simugrid.assets.energyplus import EnergyPlus

STEP = datetime.timedelta(minutes=15)
LEAVE = datetime.datetime(2023, 2, 22, 8, 0, tzinfo=pytz.utc)  # people leave at 08:00
RETURN = LEAVE + 4 * STEP  # and come back at 09:00
OCCUPIED = EnergyPlus.calc_comfort_range(5.0, "at home")  # [19.2, 24.2]
ABSENT = EnergyPlus.calc_comfort_range(5.0, "absent")  # [5, 40]
LOW = OCCUPIED[0]


def band(dt):
    """Band of the step that starts at dt (what get_comfort_dt(dt) returns)."""
    return ABSENT if LEAVE <= dt < RETURN else OCCUPIED


# Indoor temperature at each time (EnergyPlus output at the end of the step before), °C.
T = {LEAVE + i * STEP: x for i, x in enumerate(
    [LOW, LOW - 1.0, LOW - 1.5, LOW - 1.8, LOW - 2.0,  # 08:00-09:00: heating off, house cools
     LOW - 0.5, LOW, LOW], start=0)}  # 09:15 still 0.5 K low, 09:30 back at the bound
T[LEAVE - STEP] = LOW  # 07:45, held at the lower bound
STEPS = sorted(t for t in T if t + STEP in T)  # 07:45 ... 09:30

LOOKUPS = {  # name: time asked for, relative to the step start t
    "as coded": -STEP,
    "fix": datetime.timedelta(0),
    "t + Δt": STEP,
}


class House(EnergyPlus):
    """Fake house. calculate_kpi asks for the band at prev_step = t - Δt; the house answers
    for t + shift, the same as changing that argument in custom_classes.py:88."""

    def __init__(self, shift):
        self._saved_readings = None
        self.shift = shift

    def get_comfort_dt(self, dt, mode="approximated", cached=True):
        return band(dt + STEP + self.shift)


def kpi_per_step(shift):
    """Julian's calculate_kpi, called the way simugrid calls it: discomfort booked per step."""
    house = House(shift)
    kpi = DayAheadEngie()
    kpi.microgrid = SimpleNamespace(time_step=STEP, utc_datetime=None, assets=[house])
    out = {}
    for t in [STEPS[0] - STEP] + STEPS:  # the first call only stores T(t+Δt)
        house._saved_readings = {"indoor_temp_C": T[t + STEP]}
        kpi.microgrid.utc_datetime = t  # clock not advanced yet
        before = kpi.KPIs["discomfort"]
        kpi.calculate_kpi()
        out[t] = kpi.KPIs["discomfort"] - before
    return {t: out[t] for t in STEPS}


def eq_per_step():
    """PhD eq. (7.21): step t -> t+1 against the band of step t."""
    return {t: discomfort_calc(band(t), T[t], T[t + STEP], STEP) for t in STEPS}


def run():
    return eq_per_step(), {name: kpi_per_step(s) for name, s in LOOKUPS.items()}


def show(eq, kpis):
    names = list(kpis)
    print(f"\n{'step':13} {'people':7} {'indoor °C':14} {'eq. (7.21)':>10}"
          + "".join(f" {n:>10}" for n in names))
    for t in STEPS:
        who = "away" if band(t) is ABSENT else "home"
        print(f"{t:%H:%M}-{t + STEP:%H:%M}   {who:7} {T[t]:.1f} -> {T[t + STEP]:.1f}   {eq[t]:10.4f}"
              + "".join(f" {kpis[n][t]:10.4f}" for n in names))
    print(f"{'total, Kh':37} {sum(eq.values()):10.4f}"
          + "".join(f" {sum(kpis[n].values()):10.4f}" for n in names) + "\n")


def test_fix_equals_eq_7_21_on_every_step():
    eq, kpis = run()
    show(eq, kpis)
    assert all(abs(kpis["fix"][t] - eq[t]) < 1e-12 for t in STEPS)


def test_as_coded_books_departure_and_misses_return():
    eq, kpis = run()
    assert eq[LEAVE] == 0 and abs(kpis["as coded"][LEAVE] - 0.125) < 1e-9  # nobody home, 0.125 Kh
    assert eq[RETURN] > 0 and kpis["as coded"][RETURN] == 0  # people home and cold, 0 Kh


def test_plus_step_books_before_people_return():
    eq, kpis = run()
    last_away = RETURN - STEP
    assert eq[last_away] == 0 and kpis["t + Δt"][last_away] > 0  # house still empty
    assert eq[LEAVE - STEP] == kpis["t + Δt"][LEAVE - STEP] == 0  # departure: right by chance


if __name__ == "__main__":
    show(*run())

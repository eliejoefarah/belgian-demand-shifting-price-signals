"""Phase 4, MEF "via model" route: forecast merit demand -> dispatch model -> forecast MEF.

Run from the repo root:  python -u -m experiments.phase4_mef_via_model
Needs results/phase4/backtest_forecasts.parquet (experiments.phase4_backtest).

For each delivery day D of 2022-23, with information available at the cutoff (14:00 Brussels D-1):
- demand: Chronos-2 (with covariates) median forecast of D_t, the merit demand (backtest target
  merit_demand_mw);
- availability: unit capacity minus the outages known at the cutoff. The download holds only the
  latest revision of each ENTSO-E notice (one row per mrid), so the first publication time is lost:
  ~70-80 % of the merit units' planned-maintenance MWh sit in notices whose latest revision was
  created after the outage started (revisions of maintenance announced long before; temp_phase4_log.md
  §17). Rule used: planned maintenance = known (with its final dates/MW: small look-ahead on
  extensions and early returns); unplanned outage = known only if its notice was created at or
  before the cutoff (unplanned trips are published within hours of the start, so in practice they
  are unknown for the day they start). KNOWN_RULE = "created" gives the strict rule instead
  (every notice by its latest-revision time; too pessimistic).
- the merit-order stack (price_signals.dispatch_model.merit_order_dispatch) gives the marginal
  unit; its rate is the forecast MEF.

Variants (to separate the two error sources):
- via_model:          forecast D_t + outages known at the cutoff  (the real day-ahead route)
- via_model_final_out: forecast D_t + final outage list            (demand error only)
- actual_d_known_out: actual D_t + outages known at the cutoff     (outage-information error only)
- direct:             Chronos-2 forecast of the MEF itself (backtest variant chronos_cov)
Reference: the Phase 3 MEF (actual D_t, final outages) = backtest "actual".

Scored on the hours where every variant has an MEF (no shortage hour): MAE, bias, and the
hour-picking share (visualization_scripts.phase4_hour_picking, k = 4 and 8).
Capacity per unit = max(ENTSO-E capacity, highest observed output of the year), as in Phase 3
(the observed maximum is mild look-ahead; it changes the stack only when a unit runs above its rating).

Outputs: results/phase4/mef_via_model_hourly.parquet, results/phase4/mef_via_model_errors.csv.
Log: temp_phase4_log.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.phase4_backtest import BRU, cutoff_for, day_hours
from price_signals.dispatch_model import (available_capacity, load_outages, load_unit_generation,
                                          lost_capacity, merit_order_dispatch)
from price_signals.units import load_units
from visualization_scripts.phase4_hour_picking import day_capture

OUT = Path("results/phase4")
KNOWN_RULE = "planned_known"   # or "created" (strict: latest-revision time only)


def known_availability(merit: pd.DataFrame, gen: pd.DataFrame, outages: pd.DataFrame, year: int,
                       days: list[str]) -> pd.DataFrame:
    """Hourly available MW per merit unit, using per day only the notices created by its cutoff."""
    cap = np.maximum(merit[f"capacity_mw_{year}"].to_numpy(), gen[merit["unit"]].max().to_numpy())
    eics = list(merit["eic"])
    o = outages[outages["production_resource_id"].isin(eics)].copy()
    o["created"] = pd.to_datetime(o["created_doc_time"], utc=True)
    parts = []
    for day in days:
        d0 = pd.Timestamp(day, tz=BRU)
        hours = day_hours(d0)
        known = (o["created"] <= cutoff_for(d0))
        if KNOWN_RULE == "planned_known":
            known |= o["businesstype"].eq("Planned maintenance")
        sel = o[known & (o["start"] < hours[-1] + pd.Timedelta("1h")) & (o["end"] > hours[0])]
        lost = lost_capacity(sel, eics, hours).to_numpy()
        parts.append(pd.DataFrame(np.clip(cap[None, :] - lost, 0.0, cap[None, :]), index=hours,
                                  columns=list(merit["unit"])))
    return pd.concat(parts)


def mef(demand: pd.Series, avail: pd.DataFrame, rate: np.ndarray) -> pd.Series:
    r = merit_order_dispatch(demand.to_numpy(), avail.loc[demand.index].to_numpy(), rate)
    return pd.Series(np.where(r["marginal"] >= 0, rate[np.maximum(r["marginal"], 0)], np.nan), index=demand.index)


def main():
    fc = pd.read_parquet(OUT / "backtest_forecasts.parquet")
    fc = fc[fc["variant"] == "chronos_cov"]
    dem = fc[fc["target"] == "merit_demand_mw"].set_index("timestamp")
    direct = fc[fc["target"] == "mef"].set_index("timestamp")
    rows = []
    for year in (2022, 2023):
        units = load_units(year)
        merit = units[units["role"] == "merit"].reset_index(drop=True)
        rate = merit["ef_g_per_kwh"].to_numpy()
        gen = load_unit_generation(year, merit)
        outages = load_outages(year)
        final = available_capacity(merit, gen, outages, year)
        dy = dem[dem["day"].str.startswith(str(year))]
        known = known_availability(merit, gen, outages, year, sorted(dy["day"].unique()))
        lost_info = (final.loc[dy.index].sum(axis=1) - known.loc[dy.index].sum(axis=1))
        print(f"{year}: {dy['day'].nunique()} days; available merit MW known at cutoff minus final: "
              f"mean {(-lost_info).mean():.0f} MW, hours where known > final: {(lost_info < -1).mean():.1%}")
        rows.append(pd.DataFrame({
            "day": dy["day"],
            "via_model": mef(dy["q0.5"], known, rate),
            "via_model_final_out": mef(dy["q0.5"], final, rate),
            "actual_d_known_out": mef(dy["actual"], known, rate),
            "phase3_recomputed": mef(dy["actual"], final, rate),
        }, index=dy.index))
    h = pd.concat(rows)
    h["actual"] = direct["actual"].reindex(h.index)
    h["direct"] = direct["q0.5"].reindex(h.index)
    same = (h["phase3_recomputed"] - h["actual"]).abs().max()
    print(f"check: recomputed Phase 3 MEF vs backtest actual, max abs diff {same:.3g} g/kWh")
    h.to_parquet(OUT / "mef_via_model_hourly.parquet")

    variants = ["direct", "via_model", "via_model_final_out", "actual_d_known_out"]
    ok = h[["actual"] + variants].notna().all(axis=1)
    print(f"scored hours: {ok.sum()} of {len(h)} (dropped = a shortage hour in some variant or no direct forecast)")
    s = h[ok]
    out = []
    for v in variants:
        e = s[v] - s["actual"]
        r = {"variant": v, "n_hours": len(s), "mae": e.abs().mean(), "bias": e.mean(),
             "exact_hours_pct": 100 * (e.abs() < 1e-6).mean()}
        for k in (4, 8):
            c = [day_capture(g.rename(columns={v: "q0.5"}), k) for _, g in s.groupby("day")]
            c = [x for x in c if x is not None]
            r[f"captured_k{k}_pct"] = 100 * sum(x[0] for x in c) / sum(x[1] for x in c)
        out.append(r)
    res = pd.DataFrame(out)
    res.to_csv(OUT / "mef_via_model_errors.csv", index=False)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

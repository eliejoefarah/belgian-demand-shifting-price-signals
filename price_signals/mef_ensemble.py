"""Item 5, expected-MEF ensemble (temp_phase3_log.md, "Expected-MEF ensemble", pre-registered 26 Nov).

Scenario inputs for the day-ahead PyPSA model: the 14:00 D-1 forecast inputs (pypsa_model.load_forecast_inputs)
plus one whole past day of input errors (actual - forecast), drawn per (scenario, delivery day) from the days
D-30 ... D-2 (Brussels days; D-2 = the last day fully observed before 14:00 D-1). Perturbed inputs: per-zone
demand and renewables. One day's error vector (24 h x 5 zones x 2 inputs) is kept whole, so the within-day,
cross-zone and demand-renewables correlations of the errors are kept. Days with fewer than MIN_POOL pool days
keep zero error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BRU = "Europe/Brussels"
VARS = ("demand", "renewables")
POOL_FIRST, POOL_LAST = 30, 2       # pool = D-30 ... D-2
MIN_POOL = 7


def local_day_hour(index: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, np.ndarray]:
    loc = index.tz_convert(BRU)
    return loc.tz_localize(None).normalize(), loc.hour.to_numpy()


def error_table(actual: dict[str, pd.DataFrame], forecast: dict[str, pd.DataFrame],
                zones: list[str]) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Errors (actual - forecast) as an array [day, local hour 0..23, var, zone], days with any NaN removed.
    DST: the doubled autumn hour keeps its first occurrence; the missing spring hour takes the previous hour."""
    days_all = None
    arrs = []
    for v in VARS:
        e = (actual[v][zones] - forecast[v][zones]).dropna(how="all")
        day, hour = local_day_hour(e.index)
        g = e.groupby([day, hour]).first()
        days = g.index.get_level_values(0).unique()
        full = pd.MultiIndex.from_product([days, range(24)])
        g = g.reindex(full).groupby(level=0).ffill()
        days_all = days if days_all is None else days_all.intersection(days)
        arrs.append(g)
    out = np.stack([a.loc[days_all].to_numpy().reshape(len(days_all), 24, len(zones)) for a in arrs], axis=2)
    ok = ~np.isnan(out).any(axis=(1, 2, 3))
    return pd.DatetimeIndex(days_all[ok]), out[ok]


def draw_days(delivery_days: pd.DatetimeIndex, pool_days: pd.DatetimeIndex, scenario: int,
              seed: int = 0) -> pd.Series:
    """Source error day per delivery day for one scenario (NaT = fewer than MIN_POOL pool days: zero error).
    The generator depends on (seed, scenario) only, so scenario s is the same whatever the ensemble size."""
    rng = np.random.default_rng([seed, scenario])
    pool = pd.DatetimeIndex(pool_days).sort_values()
    out = {}
    for d in delivery_days:
        lo, hi = d - pd.Timedelta(days=POOL_FIRST), d - pd.Timedelta(days=POOL_LAST)
        cand = pool[(pool >= lo) & (pool <= hi)]
        out[d] = cand[rng.integers(len(cand))] if len(cand) >= MIN_POOL else pd.NaT
    return pd.Series(out, dtype="datetime64[ns]")


def perturb(fc: dict[str, pd.DataFrame], err_days: pd.DatetimeIndex, err: np.ndarray, src: pd.Series,
            zones: list[str]) -> dict[str, pd.DataFrame]:
    """Forecast inputs + the drawn error day for each delivery day; renewables clipped at >= 0. Returns new frames
    for demand and renewables (other keys untouched, shared)."""
    out = dict(fc)
    pos = pd.Series(np.arange(len(err_days)), index=err_days)
    for vi, v in enumerate(VARS):
        df = fc[v].copy()
        day, hour = local_day_hour(df.index)
        s = src.reindex(day).to_numpy()
        has = ~pd.isna(s)
        rows = np.where(has)[0]
        k = pos.reindex(pd.DatetimeIndex(s[has])).to_numpy()
        if np.isnan(k).any():
            raise ValueError("drawn error day not in the error table")
        add = err[k.astype(int), hour[has], vi, :]
        vals = df[zones].to_numpy(copy=True)
        vals[rows] += add
        df[zones] = vals
        if v == "renewables":
            df[zones] = df[zones].clip(lower=0)
        out[v] = df
    return out

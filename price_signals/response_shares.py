"""Who meets a change in Belgian residual load (data, not model): temp_phase3_log.md 5.31.

hourly_balance(year): hourly Belgian balance from the ENTSO-E files (per-unit merit CCGTs, fixed
large gas, small gas = Fossil Gas per type - per-unit gas, nuclear, wind, solar, pumped storage net,
other, net imports, load). Moved here from data/analysis/hourly_balance.py (untracked) on 18 Nov so
the deck figure is drawn from tracked code; same logic.

response_shares(year): OLS slope without intercept of the change of each category on the change of
residual load (load - wind - solar), for hourly changes and for day-to-day changes of daily means.
Slope x 100 = share (%) of a residual-load change met by that category.

    python -c "from price_signals.response_shares import response_shares; print(response_shares(2023))"
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from price_signals.units import load_units

GROUPS = {
    "10 CCGTs": None,                                   # sum of the merit units
    "fixed large gas": ["FIXED large gas"],
    "small gas": ["SMALL gas (rest)"],
    "nuclear": ["Nuclear"],
    "pumped storage": ["Pumped storage (net)"],
    "other": ["Other (bio/waste/oil/hydro/other)"],
    "net imports": ["Net imports"],
}


def _utc(df: pd.DataFrame) -> pd.DataFrame:
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def hourly_balance(year: int) -> tuple[pd.DataFrame, list[str]]:
    u = load_units(year)
    g = pd.read_csv(f"data/entsoe_be_{year}_generation_per_plant.csv", header=[0, 1, 2], index_col=0)
    gas_cols = [c for c, t in zip(g.columns.get_level_values(0), g.columns.get_level_values(1)) if t == "Fossil Gas"]
    g.columns = g.columns.get_level_values(0)
    g = _utc(g)
    mix = pd.read_csv(f"data/entsoe_be_{year}_generation.csv", header=[0, 1], index_col=0)
    agg = _utc(mix.xs("Actual Aggregated", axis=1, level=1).T.groupby(level=0).sum(min_count=1).T)
    cons = _utc(mix.xs("Actual Consumption", axis=1, level=1).T.groupby(level=0).sum(min_count=1).T)
    load = _utc(pd.read_csv(f"data/entsoe_be_{year}_load.csv", index_col=0)).resample("1h").mean()["Actual Load"]
    flows = {}
    for name in ("imports", "exports"):
        f = _utc(pd.read_csv(f"data/entsoe_be_{year}_{name}.csv", index_col=0)).drop(columns="sum")
        flows[name] = f.resample("1h").mean().sum(axis=1, min_count=1)
    h = pd.DataFrame(index=agg.index)
    merit = u[u.role == "merit"]
    for _, r in merit.iterrows():
        h[r.unit] = g[r.generation_columns].sum(axis=1)
    fixed_gas = [c for _, r in u[(u.role == "fixed") & (u.unit != "RODENHUIZE 4")].iterrows() for c in r.generation_columns]
    h["FIXED large gas"] = g[fixed_gas].sum(axis=1)
    h["SMALL gas (rest)"] = agg["Fossil Gas"].fillna(0) - g[gas_cols].sum(axis=1)
    h["Nuclear"] = agg["Nuclear"].fillna(0)
    h["Wind"] = agg[["Wind Onshore", "Wind Offshore"]].sum(axis=1)
    h["Solar"] = agg["Solar"].fillna(0)
    h["Pumped storage (net)"] = agg["Hydro Pumped Storage"].fillna(0) - cons.sum(axis=1)
    other = [c for c in agg.columns
             if c not in ("Fossil Gas", "Nuclear", "Wind Onshore", "Wind Offshore", "Solar", "Hydro Pumped Storage")]
    h["Other (bio/waste/oil/hydro/other)"] = agg[other].sum(axis=1)
    h["Net imports"] = flows["imports"] - flows["exports"]
    h["LOAD"] = load
    return h, list(merit.unit)


def slope_shares(cats: pd.DataFrame, residual: pd.Series) -> pd.Series:
    """Share (%) of a change in `residual` met by each column: OLS slope through the origin of the
    column's changes on the residual's changes (rows with any NaN dropped)."""
    df = pd.concat([cats, residual.rename("_r")], axis=1).dropna()
    x = df.pop("_r").to_numpy()
    return pd.Series(df.to_numpy().T @ x / (x @ x) * 100, index=df.columns)


def response_shares(year: int) -> pd.DataFrame:
    """Rows = GROUPS, columns hourly / daily: % of a residual-load change met (temp_phase3_log.md 5.31)."""
    h, merit = hourly_balance(year)
    cats = pd.DataFrame({k: h[merit if v is None else v].sum(axis=1) for k, v in GROUPS.items()})
    residual = h["LOAD"] - h["Wind"] - h["Solar"]
    daily = lambda s: s.tz_convert("Europe/Brussels").resample("1D").mean()   # noqa: E731
    out = pd.DataFrame({
        "hourly": slope_shares(cats.diff(), residual.diff()),
        "daily": slope_shares(daily(cats).diff(), daily(residual).diff()),
    })
    out.loc["total"] = out.sum()
    return out


BORDERS = ("FR", "NL", "DE_LU", "GB")


def border_shares(year: int) -> pd.DataFrame:
    """Rows = BORDERS, columns hourly / daily: % of a residual-load change met by the net physical
    import over each Belgian border (ENTSO-E imports - exports per neighbour, hourly means). The four
    rows sum to the 'net imports' row of response_shares. A physical flow is not the neighbour's own
    generation (loop and transit flows cross several borders), so this is a border view, not a
    generation view (added 19 Nov for the deck figure 6_response.png)."""
    h, _ = hourly_balance(year)
    f = {n: _utc(pd.read_csv(f"data/entsoe_be_{year}_{n}.csv", index_col=0)).drop(columns="sum")
         .resample("1h").mean() for n in ("imports", "exports")}
    net = (f["imports"] - f["exports"]).reindex(h.index)[list(BORDERS)]
    residual = h["LOAD"] - h["Wind"] - h["Solar"]
    daily = lambda s: s.tz_convert("Europe/Brussels").resample("1D").mean()   # noqa: E731
    return pd.DataFrame({
        "hourly": slope_shares(net.diff(), residual.diff()),
        "daily": slope_shares(daily(net).diff(), daily(residual).diff()),
    })

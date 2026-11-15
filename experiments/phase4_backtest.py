"""Phase 4 backtest: Chronos-2 day-ahead forecasts for every delivery day of 2022-2023.

Run from the repo root:  python -u -m experiments.phase4_backtest [--days N] [--targets ...]

For each delivery day D (Brussels calendar day) the forecast is made at the MPC re-plan time,
14:00 Brussels on D-1 (the cutoff):
- context = hourly history strictly before the cutoff (at most 8192 h, Chronos-2's context
  length; 2021 is loaded so that early-2022 days have history where the target exists in 2021);
- forecast = 35 hourly steps from the cutoff, i.e. to the end of D (33-35 h depending on DST);
  only D's hours are scored.
Covariates, all published before 14:00 D-1 (temp_phase4_log.md 12, docs/chronos2.md):
Elia day-ahead 11AM wind and solar, Elia week-ahead load, ENTSO-E day-ahead net position
(market-coupling result, ~12:57). They are given as past + known-future covariates.

Targets (hourly, UTC):
- gas_mw:          ENTSO-E actual "Fossil Gas" generation (2021-2023)
- gas_share:       Fossil Gas / total generation (carbon_intensity.gas_share; 2021-2023)
- merit_demand_mw: D_t, energy left for the 10 merit CCGTs (Phase 3 dispatch input; 2022-2023)
- mef:             Phase 3 main MEF, g/kWh (direct route; 2022-2023; NaN in shortage hours)

Variants: chronos_cov (with covariates), chronos_nocov (target history only), and two
persistence baselines on Brussels wall-clock time: same hour 2 days earlier (the last full
day known at 14:00 D-1) and 7 days earlier.

Outputs (results/phase4/): backtest_forecasts.parquet (one row per target x variant x hour,
with quantiles and actual), backtest_errors.csv (MAE, RMSE, P10-P90 / P5-P95 coverage by
target x variant x group). Log: temp_phase4_log.md.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals.carbon_intensity import gas_share
from price_signals.load_generation_mix import load_generation_mix

BRU = "Europe/Brussels"
CUTOFF_HOUR = 14              # Brussels, on D-1
PRED_LEN = 35                 # hours from the cutoff; covers D in all DST cases
MAX_CONTEXT = 8192            # Chronos-2 context length (model config)
MIN_CONTEXT = 168             # skip a day if the target has < 1 week of history before the cutoff
QUANTILES = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
COVARIATES = ["wind_11h", "solar_11h", "load_week", "net_position_da"]
OUT = Path("results/phase4")


# ---------------------------------------------------------------- data
def _elia(name: str, col: str, years) -> pd.Series:
    """Elia file -> hourly UTC series (summed over regions / on-offshore, mean over the hour)."""
    parts = []
    for y in years:
        d = pd.read_csv(f"data/elia_{name}_{y}.csv", encoding="utf-8-sig")
        d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
        parts.append(d.groupby("datetime")[col].sum(min_count=1))
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()].resample("1h").mean()


def _entsoe_series(name: str, years) -> pd.Series:
    parts = []
    for y in years:
        path = Path(f"data/entsoe_be_{y}_{name}.csv")
        if not path.exists():                      # e.g. 2021 not downloaded yet: context gets NaN (masked)
            print(f"WARNING: {path} missing, left as NaN", flush=True)
            continue
        d = pd.read_csv(path, index_col=0)
        d.index = pd.to_datetime(d.index, utc=True)
        parts.append(d.iloc[:, 0])
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()].resample("1h").mean()


def load_covariates(years=(2021, 2022, 2023)) -> pd.DataFrame:
    return pd.DataFrame({
        "wind_11h": _elia("wind", "dayahead11hforecast", years),
        "solar_11h": _elia("solar", "dayahead11hforecast", years),
        "load_week": _elia("load", "weekaheadforecast", years),
        "net_position_da": _entsoe_series("net_position_dayahead", years),
    })


def load_targets() -> pd.DataFrame:
    mix = pd.concat([load_generation_mix(f"data/entsoe_be_{y}_generation.csv") for y in (2021, 2022, 2023)])
    mix.index = mix.index.tz_convert("UTC")
    mix = mix[~mix.index.duplicated()].sort_index()
    gas = mix["Fossil Gas"].resample("1h").mean()
    share = gas_share(mix).resample("1h").mean()
    sig = pd.concat([pd.read_csv(f"results/phase3/grid_signals_{y}_hourly.csv", index_col=0) for y in (2022, 2023)])
    sig.index = pd.to_datetime(sig.index, utc=True)
    return pd.DataFrame({
        "gas_mw": gas,
        "gas_share": share,
        "merit_demand_mw": sig["demand_mw"],
        "mef": sig["mef_g_per_kwh"],
    })


# ---------------------------------------------------------------- forecast windows
def cutoff_for(day: pd.Timestamp) -> pd.Timestamp:
    """14:00 Brussels on D-1, in UTC. `day` = midnight Brussels of D."""
    prev = (day.tz_localize(None) - pd.Timedelta(days=1)).normalize()            # wall-clock D-1
    return (prev + pd.Timedelta(hours=CUTOFF_HOUR)).tz_localize(BRU).tz_convert("UTC")


def day_hours(day: pd.Timestamp) -> pd.DatetimeIndex:
    """UTC hours of Brussels day D (23, 24 or 25)."""
    nxt = (day.tz_localize(None) + pd.Timedelta(days=1)).normalize().tz_localize(BRU)
    return pd.date_range(day.tz_convert("UTC"), nxt.tz_convert("UTC"), freq="1h", inclusive="left")


def build_batch(series: pd.Series, cov: pd.DataFrame | None, days) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Long context / future frames, one item per delivery day. Timestamps tz-naive UTC."""
    ctx, fut = [], []
    for day in days:
        c = cutoff_for(day)
        start = max(series.first_valid_index(), c - pd.Timedelta(hours=MAX_CONTEXT))
        hist_idx = pd.date_range(start, c, freq="1h", inclusive="left")          # strictly before cutoff
        h = pd.DataFrame({"target": series.reindex(hist_idx).to_numpy()}, index=hist_idx)
        if cov is not None:
            h = h.join(cov.reindex(hist_idx))
        h["item_id"] = str(day.date())
        ctx.append(h)
        if cov is not None:
            fidx = pd.date_range(c, periods=PRED_LEN, freq="1h")
            f = cov.reindex(fidx).copy()
            f["item_id"] = str(day.date())
            fut.append(f)
    def tidy(frames):
        d = pd.concat(frames)
        d.index = d.index.tz_localize(None)
        return d.rename_axis("timestamp").reset_index()
    return tidy(ctx), (tidy(fut) if cov is not None else None)


def usable_days(series: pd.Series, days) -> list:
    """Days whose target has at least MIN_CONTEXT non-missing hours before the cutoff."""
    ok = []
    for day in days:
        c = cutoff_for(day)
        if series.loc[c - pd.Timedelta(hours=MAX_CONTEXT): c - pd.Timedelta(hours=1)].notna().sum() >= MIN_CONTEXT:
            ok.append(day)
    return ok


def run_chronos(pipe, series, cov, days, batch_days: int) -> pd.DataFrame:
    out = []
    days = usable_days(series, days)
    if not days:
        return pd.DataFrame(columns=["item_id", "timestamp"])
    for i in range(0, len(days), batch_days):
        chunk = days[i:i + batch_days]
        ctx, fut = build_batch(series, cov, chunk)
        assert all(ctx.groupby("item_id")["timestamp"].max().map(pd.Timestamp)
                   < pd.Series({str(d.date()): cutoff_for(d).tz_localize(None) for d in chunk}).reindex(
                       ctx.groupby("item_id")["timestamp"].max().index)), "context reaches the cutoff"
        p = pipe.predict_df(ctx, future_df=fut, prediction_length=PRED_LEN, quantile_levels=QUANTILES,
                            cross_learning=False)                                 # days never see each other
        p["timestamp"] = pd.to_datetime(p["timestamp"]).dt.tz_localize("UTC")
        out.append(p)
    return pd.concat(out, ignore_index=True)


def baseline(series: pd.Series, idx: pd.DatetimeIndex, days_back: int) -> np.ndarray:
    """Same Brussels wall-clock hour `days_back` days earlier (NaN if that hour doesn't exist)."""
    local = idx.tz_convert(BRU)
    back = pd.DatetimeIndex([t - pd.DateOffset(days=days_back) for t in local]).tz_convert("UTC")
    return series.reindex(back).to_numpy()


# ---------------------------------------------------------------- evaluation
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def errors(fc: pd.DataFrame) -> pd.DataFrame:
    """Errors on the hours where the actual and EVERY variant's median exist (same sample)."""
    fc = fc.dropna(subset=["actual"])
    n_var = fc["variant"].nunique()
    ok = fc.dropna(subset=["q0.5"]).groupby(["target", "timestamp"])["variant"].nunique() == n_var
    keep = ok[ok].index
    fc = fc.set_index(["target", "timestamp"]).loc[lambda d: d.index.isin(keep)].reset_index().copy()
    local = fc["timestamp"].dt.tz_convert(BRU)
    fc["hour"] = local.dt.hour
    fc["season"] = local.dt.month.map(SEASON)
    fc["year"] = local.dt.year
    fc["err"] = fc["q0.5"] - fc["actual"]
    has_q = fc["q0.1"].notna()
    fc["in80"] = np.where(has_q, (fc["actual"] >= fc["q0.1"]) & (fc["actual"] <= fc["q0.9"]), np.nan)
    fc["in90"] = np.where(has_q, (fc["actual"] >= fc["q0.05"]) & (fc["actual"] <= fc["q0.95"]), np.nan)
    rows = []
    for group in ("all", "year", "season", "hour"):
        keys = ["target", "variant"] + ([] if group == "all" else [group])
        for k, g in fc.groupby(keys):
            k = k if isinstance(k, tuple) else (k,)
            rows.append({"target": k[0], "variant": k[1], "group": group,
                         "value": "all" if group == "all" else k[2], "n": len(g),
                         "mae": g["err"].abs().mean(), "rmse": np.sqrt((g["err"] ** 2).mean()),
                         "bias": g["err"].mean(), "mean_actual": g["actual"].mean(),
                         "cover_p10_p90": g["in80"].mean(), "cover_p5_p95": g["in90"].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=None, help="only the first N delivery days (test)")
    ap.add_argument("--targets", nargs="+", default=["gas_mw", "gas_share", "merit_demand_mw", "mef"])
    ap.add_argument("--batch-days", type=int, default=32)
    ap.add_argument("--name", default="backtest")
    a = ap.parse_args()

    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    targets, cov = load_targets(), load_covariates()
    days = list(pd.date_range("2022-01-01", "2023-12-31", freq="D", tz=BRU))[: a.days]
    print(f"{len(days)} delivery days, targets {a.targets}", flush=True)
    print("covariate coverage 2022-23 (share of hours present):",
          cov.loc["2022":"2023"].notna().mean().round(4).to_dict(), flush=True)

    rows = []
    for tname in a.targets:
        s = targets[tname]
        for variant, c in (("chronos_cov", cov), ("chronos_nocov", None)):
            t0 = time.time()
            p = run_chronos(pipe, s, c, days, a.batch_days)
            print(f"{tname} {variant}: {time.time() - t0:.0f} s", flush=True)
            p = p.rename(columns={str(q): f"q{q}" for q in QUANTILES})
            for day in days:
                hrs = day_hours(day)
                d = p[p["item_id"] == str(day.date())].set_index("timestamp").reindex(hrs)
                f = d[[f"q{q}" for q in QUANTILES]].copy()
                f["variant"] = variant
                rows.append(f.assign(target=tname, day=str(day.date()), actual=s.reindex(hrs).to_numpy()))
        for variant, back in (("persist_2d", 2), ("persist_7d", 7)):
            for day in days:
                hrs = day_hours(day)
                f = pd.DataFrame(index=hrs, columns=[f"q{q}" for q in QUANTILES], dtype=float)
                f["q0.5"] = baseline(s, hrs, back)
                rows.append(f.assign(variant=variant, target=tname, day=str(day.date()), actual=s.reindex(hrs).to_numpy()))

    fc = pd.concat(rows).rename_axis("timestamp").reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(OUT / f"{a.name}_forecasts.parquet")
    err = errors(fc)
    err.to_csv(OUT / f"{a.name}_errors.csv", index=False)
    summ = err[err["group"].isin(["all", "year"])].pivot_table(
        index=["target", "variant"], columns="value", values="mae").round(3)
    print("\nMAE (all / per year):\n", summ.to_string())
    cov_tab = err[err["group"] == "all"].set_index(["target", "variant"])[["cover_p10_p90", "cover_p5_p95", "bias"]].round(3)
    print("\ncoverage and bias:\n", cov_tab.dropna(subset=["cover_p10_p90"]).to_string())


if __name__ == "__main__":
    main()

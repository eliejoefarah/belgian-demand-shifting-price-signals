"""Phase 5 quick offline hypothesis tests (temp_phase5_log.md §5, pre-registered 26 Nov).

    python -u -m experiments.phase5_quick_hypotheses [--ref cong | soft] baselines     # H-A
    python -u -m experiments.phase5_quick_hypotheses [--ref cong | soft] ranker        # H-B
    python -u -m experiments.phase5_quick_hypotheses [--ref cong | soft] fleet [--workers 6]   # H-C (PyPSA re-solves)

Metric (as item 5): captured k=4 / k=8 of the PyPSA-backcast MEF reduction, per Brussels day
(visualization_scripts.phase4_hour_picking.day_capture). --ref: the backcast scored on (default cong = the scoring MEF,
pypsa_model.SCORING_TAG, 30 Nov; soft = the cap7d_soft backcast of the 26 Nov runs). H-C re-solves with the same
model (cong: pypsa_model.response with anchor be_nom_cong). Outputs in results/phase5/quick_*{suffix}.csv
(suffix '' for cong, '_ref-soft' for soft).
No MPC runs; everything from saved result files, except H-C which re-solves PyPSA months.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import pypsa_model as pm
from visualization_scripts.phase4_hour_picking import day_capture

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results" / "phase3"
OUT = ROOT / "results" / "phase5"
BRU = "Europe/Brussels"
BASE = pm.SOFT_TAG              # prefix of the day-ahead (forecast-input) runs
YEARS = (2022, 2023)
REF = "cong"                    # set from --ref in main()


def _read(path, col=None):
    d = pd.read_csv(path, index_col=0)
    d.index = pd.to_datetime(d.index, utc=True)
    return d if col is None else d[col]


def ref_mef(year, ref=None):
    return pm.load_mef(year, pm.REF_TAGS[ref or REF])


def out_csv(name):
    return OUT / f"{name}{pm.ref_suffix(REF)}.csv"


def day_key(idx):
    return idx.tz_convert(BRU).strftime("%Y-%m-%d")


def capture(actual: pd.Series, signal: pd.Series, k: int) -> float:
    df = pd.DataFrame({"a": actual, "s": signal}).dropna()
    gain = best = 0.0
    for _, g in df.groupby(day_key(df.index)):
        c = day_capture(g.rename(columns={"a": "actual", "s": "q0.5"}), k)
        if c is not None:
            gain += c[0]
            best += c[1]
    return 100 * gain / best


# ------------------------------------------------------------------ signals and features
def da_prices(year):
    return _read(ROOT / "data" / "pypsa_inputs" / str(year) / "da_prices_observed.csv")


def ensemble_mean(year):
    ens = ROOT / "results" / "phase3" / "pypsa" / "ensemble"
    m = pd.concat({s: _read(ens / f"{year}_s{s:02d}_hourly.csv", "mef_g_per_kwh") for s in range(20)}, axis=1)
    return m.mean(axis=1).where(m.notna().sum(axis=1) >= 10)


def chronos(target):
    d = pd.read_parquet(ROOT / "results" / "phase4" / "backtest_forecasts.parquet")
    d = d[(d.target == target) & (d.variant == "chronos_cov")].set_index("timestamp")["q0.5"]
    d.index = pd.to_datetime(d.index, utc=True)
    return d[~d.index.duplicated()]


def option_a_via():
    d = pd.read_parquet(ROOT / "results" / "phase4" / "mef_via_model_hourly.parquet")["via_model"]
    d.index = pd.to_datetime(d.index, utc=True)
    return d


def aef(year):
    return _read(P3 / f"grid_signals_{year}_hourly.csv", "aef_direct_g_per_kwh")


def features(year) -> pd.DataFrame:
    from experiments.phase4_backtest import load_covariates
    ref = ref_mef(year)
    idx = ref.index
    loc = idx.tz_convert(BRU)
    X = pd.DataFrame({"hour": loc.hour, "dow": loc.dayofweek, "month": loc.month}, index=idx)
    p = da_prices(year).reindex(idx)
    for z in p.columns:
        X[f"price_{z}"] = p[z]
        if z != "BE":
            X[f"spread_BE_{z}"] = p["BE"] - p[z]
    X["price_rank_in_day"] = X.groupby(day_key(idx))["price_BE"].rank()
    cov = load_covariates((year - 1, year)).reindex(idx)
    for c in ("wind_11h", "solar_11h", "load_week"):
        X[c] = cov[c]
    for t in ("gas_mw", "gas_share", "merit_demand_mw", "mef"):
        X[f"chronos_{t}"] = chronos(t).reindex(idx)
    X["pypsa_fc_mef"] = _read(P3 / "pypsa" / f"{year}_{BASE}_fc_hourly.csv", "mef_g_per_kwh").reindex(idx)
    X["ensemble_mef"] = ensemble_mean(year).reindex(idx)
    X["option_a_via"] = option_a_via().reindex(idx)
    X["persist7d_mef"] = ref.shift(168, freq="h").reindex(idx)
    fdir = ROOT / "data" / "pypsa_inputs_forecast" / str(year)
    for name in ("demand", "renewables"):
        f = _read(fdir / f"{name}.csv").reindex(idx)
        for z in f.columns:
            X[f"fc_{name}_{z}"] = f[z]
    X["fc_residual_BE"] = X["fc_demand_BE"] - X["fc_renewables_BE"]
    return X


# ------------------------------------------------------------------ H-A
def cmd_baselines(a):
    rows = []
    for y in YEARS:
        ref = ref_mef(y)
        price = da_prices(y)["BE"]
        ens = ensemble_mean(y)
        sig = {"backcast MEF (perfect, sanity)": ref, "DA price": price, "AEF (perfect info)": aef(y),
               "Chronos-2 gas share (DA)": chronos("gas_share"), "option (a) via (DA)": option_a_via(),
               "ensemble mean MEF (DA)": ens, "persistence 7d": ref.shift(168, freq="h")}
        for lam in (25, 50, 85, 100, 200, 500, 1000):           # EUR/t: price + lam * MEF[t/MWh]
            sig[f"price + {lam} EUR/t x ensemble MEF"] = price + lam * ens / 1000
        common = pd.concat({n: s.reindex(ref.index) for n, s in sig.items()}, axis=1).dropna().index
        for n, s in sig.items():
            s = s.reindex(common)
            rows.append({"year": y, "signal": n, "hours": len(common),
                         "co2_k4": capture(ref.reindex(common), s, 4), "co2_k8": capture(ref.reindex(common), s, 8),
                         "cost_k4": capture(price.reindex(common), s, 4)})
        print(f"{y} done", flush=True)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv("quick_baselines"), index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(out.pivot_table(index="signal", columns="year", values=["co2_k4", "cost_k4"]).round(1).to_string())


# ------------------------------------------------------------------ H-B
def cmd_ranker(a):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    data = {}
    for y in YEARS:
        X = features(y)
        r = ref_mef(y).reindex(X.index)
        ok = r.notna()
        data[y] = (X[ok], r[ok])
        print(f"{y}: {ok.sum()} h, {X.shape[1]} features", flush=True)
    rows = []
    for tr, te in ((2022, 2023), (2023, 2022)):
        Xtr, ytr = data[tr]
        Xte, yte = data[te]
        dm = lambda X, y: y - y.groupby(day_key(X.index)).transform("mean")
        low4 = lambda X, y: (y.groupby(day_key(X.index)).rank(method="first") <= 4).astype(int)
        models = {
            "MSE on MEF": (HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0), ytr, False),
            "MSE on within-day demeaned MEF": (HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                                                             random_state=0), dm(Xtr, ytr), False),
            "classifier: among the day's 4 lowest": (HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                                                                    random_state=0), low4(Xtr, ytr), True),
        }
        for name, (m, target, is_clf) in models.items():
            t0 = time.time()
            m.fit(Xtr, target)
            s = pd.Series(-m.predict_proba(Xte)[:, 1] if is_clf else m.predict(Xte), index=Xte.index)
            rows.append({"train": tr, "test": te, "model": name, "co2_k4": capture(yte, s, 4),
                         "co2_k8": capture(yte, s, 8), "fit_s": round(time.time() - t0, 1)})
            print(rows[-1], flush=True)
        for n in ("ensemble_mef", "persist7d_mef", "price_BE", "pypsa_fc_mef"):
            rows.append({"train": tr, "test": te, "model": f"feature alone: {n}",
                         "co2_k4": capture(yte, Xte[n], 4), "co2_k8": capture(yte, Xte[n], 8)})
        # 2-day persistence for the pass rule (best persistence as in item 5)
        p2 = ref_mef(te).shift(48, freq="h").reindex(Xte.index)
        rows.append({"train": tr, "test": te, "model": "persistence 2d", "co2_k4": capture(yte, p2, 4),
                     "co2_k8": capture(yte, p2, 8)})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv("quick_ranker"), index=False, float_format="%.4g")
    with pd.option_context("display.width", 200):
        print(out.round(1).to_string(index=False))


# ------------------------------------------------------------------ H-C
FLEX_KWH_PER_YEAR = 5923.9          # results/fleet/baseline_realistic_2023/summary.csv, mean energy_kwh.flexible_kwh
SHIFT_SHARE = 0.3
MONTHS = (1, 4, 7, 10)


def shift_profile(mef: pd.Series, s_mwh_day: float, k: int) -> pd.Series:
    d = pd.Series(0.0, index=mef.index)
    for _, g in mef.groupby(day_key(mef.index)):
        d.loc[g.index] -= s_mwh_day / len(g)
        low = g.dropna().nsmallest(k).index
        d.loc[low] += s_mwh_day / k
    return d


def _solve_month(args):
    import logging
    logging.disable(logging.WARNING)
    year, month, variant, n_dw, k, ref = args
    inp = pm.load_inputs(year, "main", "cap7d_soft", 0.99)
    hours = [h for h in pm.months_of(inp["demand"].index) if h.tz_convert(BRU)[0].month == month][0]
    mef = ref_mef(year, ref).reindex(hours)
    dp = pd.Series(0.0, index=hours)
    if ref == "cong":                      # anchored scoring model: base and shifted solves through response()
        if variant == "base":
            return {"year": year, "month": month, "variant": variant, "dwellings": 0, "k": 0, "co2_t": 0.0,
                    "predicted_dco2_t": 0.0, "shift_mwh": 0.0, "shed_h": 0}
        s = n_dw * FLEX_KWH_PER_YEAR / 365 * SHIFT_SHARE / 1000          # MWh per day
        dp = shift_profile(mef, s, k)
        r = pm.response(inp, hours, dp, anchor="be_nom_cong", year=year)
        return {"year": year, "month": month, "variant": variant, "dwellings": n_dw, "k": k,
                "co2_t": float(r["d_co2_t"].sum()), "predicted_dco2_t": float((mef * dp).sum() / 1000),
                "shift_mwh": float(dp.clip(lower=0).sum()), "shed_h": int((~r["slack_ok"]).sum())}
    if variant != "base":
        s = n_dw * FLEX_KWH_PER_YEAR / 365 * SHIFT_SHARE / 1000          # MWh per day
        dp = shift_profile(mef, s, k)
        inp = dict(inp)
        inp["demand"] = inp["demand"].copy()
        inp["demand"].loc[hours, "BE"] += dp
    n = pm.build_network(inp, hours)
    pm.solve(n)
    r = pm._extract(n, inp["tranches"], hours)
    shed = r["p"][[f"{z} shedding" for z in pm.ZONES]].sum(axis=1)
    return {"year": year, "month": month, "variant": variant, "dwellings": n_dw, "k": k,
            "co2_t": float(r["co2"].sum().sum()), "predicted_dco2_t": float((mef * dp).sum() / 1000),
            "shift_mwh": float(dp.clip(lower=0).sum()), "shed_h": int((shed > 1e-3).sum())}


def cmd_fleet(a):
    tasks = []
    for y in YEARS:
        for m in MONTHS:
            tasks.append((y, m, "base", 0, 0, REF))
            for n_dw in (500_000, 1_000_000):
                for k in (4, 8, 12):
                    tasks.append((y, m, f"k{k}", n_dw, k, REF))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_solve_month, tasks))
    print(f"{len(tasks)} solves in {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(res)
    base = d[d.variant == "base"].set_index(["year", "month"])["co2_t"]   # cong: co2_t is already the change (base 0)
    d["realized_dco2_t"] = d.apply(lambda r: r.co2_t - base[(r.year, r.month)], axis=1)
    v = d[d.variant != "base"]
    g = v.groupby(["dwellings", "k"])[["predicted_dco2_t", "realized_dco2_t", "shift_mwh", "shed_h"]].sum()
    g["realized_over_predicted"] = g["realized_dco2_t"] / g["predicted_dco2_t"]
    g["realized_kg_per_mwh_shifted"] = 1000 * g["realized_dco2_t"] / g["shift_mwh"]
    gy = v.groupby(["year", "dwellings", "k"])[["predicted_dco2_t", "realized_dco2_t"]].sum()
    gy["ratio"] = gy["realized_dco2_t"] / gy["predicted_dco2_t"]
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(out_csv("quick_fleet_months"), index=False, float_format="%.6g")
    g.to_csv(out_csv("quick_fleet_summary"), float_format="%.4g")
    with pd.option_context("display.width", 200):
        print(g.round(3).to_string())
        print(gy.round(3).to_string())


def main():
    global REF
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", choices=tuple(pm.REF_TAGS), default="cong")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baselines")
    sub.add_parser("ranker")
    f = sub.add_parser("fleet")
    f.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    REF = a.ref
    print(f"reference: {REF} = {pm.REF_TAGS[REF]}", flush=True)
    {"baselines": cmd_baselines, "ranker": cmd_ranker, "fleet": cmd_fleet}[a.cmd](a)


if __name__ == "__main__":
    main()

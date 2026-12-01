"""Item 5: expected-MEF ensemble (temp_phase3_log.md, "Expected-MEF ensemble", pre-registered 26 Nov).

    python -u -m experiments.phase3_item5_ensemble run 2022 --workers 6     # 20 scenarios, resumable
    python -u -m experiments.phase3_item5_ensemble run 2022 --anchored       # plan A3: anchored day-ahead model
    python -u -m experiments.phase3_item5_ensemble run 2023 --workers 6
    python -u -m experiments.phase3_item5_ensemble score [--ref cong | soft]

run: S scenario runs of the day-ahead PyPSA model (cap7d_soft, Delta 10, forecast inputs + a past day of
demand/renewables errors, price_signals.mef_ensemble), one process per scenario. Each writes
results/phase3/pypsa/ensemble/{year}_s{NN}_hourly.csv (MEF, marginal zone, BE price); existing files are skipped.
--anchored (30 Nov, plan A3): same scenarios with the BE links anchored as the scoring model (be_nom_cong) on the
day-ahead market result (ENTSO-E scheduled exchanges, 12:57 D-1) -> results/phase3/pypsa/ensemble_dam/.
score: ensemble mean (and median) MEF per hour vs the backcast reference, same metrics and baselines as
phase3_item5_forecast_eval (reference --ref: default the scoring MEF, soft = the 26 Nov cap7d_soft reference),
+ convergence (first 10 vs 20) -> results/phase3/item5_ensemble_eval{suffix}.csv.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.phase3_item5_forecast_eval import BASE, BRU, _mef, out_path, ref_arg
from price_signals import mef_ensemble as me
from price_signals import pypsa_model as pm
from visualization_scripts.phase4_hour_picking import captured

ROOT = Path(__file__).resolve().parents[1]
ENS = ROOT / "results" / "phase3" / "pypsa" / "ensemble"
OUT = ROOT / "results" / "phase3" / "item5_ensemble_eval.csv"
S_DEFAULT, MIN_VALID = 20, 10


ENS_DAM = ENS.with_name("ensemble_dam")


def _scenario_file(year: int, s: int, anchored: bool = False) -> Path:
    return (ENS_DAM if anchored else ENS) / f"{year}_s{s:02d}_hourly.csv"


def error_pool(year: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
    zones = list(pm.ZONES)
    act, fc = {v: [] for v in me.VARS}, {v: [] for v in me.VARS}
    for y in (year - 1, year):
        if not (pm.INPUTS_FC / str(y)).exists():
            continue
        a, f = pm.load_inputs(y, "main", "cap7d_soft", 0.99), pm.load_forecast_inputs(y, "cap7d_soft")
        for v in me.VARS:
            act[v].append(a[v])
            fc[v].append(f[v])
    cat = lambda xs: (lambda d: d[~d.index.duplicated()].sort_index())(pd.concat(xs))
    return me.error_table({v: cat(act[v]) for v in me.VARS}, {v: cat(fc[v]) for v in me.VARS}, zones)


def run_scenario(year: int, s: int, seed: int, anchored: bool = False) -> str:
    t0 = time.time()
    zones = list(pm.ZONES)
    fc = pm.load_forecast_inputs(year, "cap7d_soft")
    days, err = error_pool(year)
    delivery = me.local_day_hour(fc["demand"].index)[0].unique()
    src = me.draw_days(delivery, days, s, seed)
    inp = me.perturb(fc, days, err, src, zones)
    kw = dict(anchor="be_nom_cong", anchor_source="dayahead_market") if anchored else {}
    res = pm.run_year(year, delta_mw=10.0, p_max="cap7d_soft", inp=inp, forecast=True, **kw)
    h = res.hourly[["mef_g_per_kwh", "marginal_zone", "price_BE"]].copy()
    f = _scenario_file(year, s, anchored)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    h.to_csv(tmp)
    tmp.replace(f)
    return f"{year} s{s:02d}: {int(src.isna().sum())} zero-error days, {time.time() - t0:.0f} s"


def cmd_run(a):
    todo = [s for s in range(a.scenarios) if not _scenario_file(a.year, s, a.anchored).exists()]
    print(f"{a.year}: {a.scenarios - len(todo)} scenarios done, {len(todo)} to run, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_scenario, a.year, s, a.seed, a.anchored): s for s in todo}
        for f in as_completed(futs):
            try:
                print("  " + f.result(), flush=True)
            except Exception as e:                       # keep the others going; rerun retries the missing ones
                print(f"  {a.year} s{futs[f]:02d} FAILED: {e!r}", flush=True)


def ensemble(year: int, n: int, anchored: bool = False) -> dict[str, pd.Series] | None:
    files = [_scenario_file(year, s, anchored) for s in range(n)]
    if not all(f.exists() for f in files):
        return None
    m = pd.concat({i: _mef_file(f) for i, f in enumerate(files)}, axis=1)
    ok = m.notna().sum(axis=1) >= MIN_VALID
    return {"mean": m.mean(axis=1).where(ok), "median": m.median(axis=1).where(ok)}


def _mef_file(f: Path) -> pd.Series:
    h = pd.read_csv(f, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True)
    return h["mef_g_per_kwh"]


def cmd_score(a):
    out_file = out_path(OUT, a.ref)
    print(f"reference: {a.ref} = {pm.REF_TAGS[a.ref]}")
    rows, cap_rows = [], []
    for year in (2022, 2023):
        ref = _mef(year, pm.REF_TAGS[a.ref])
        full = ensemble(year, a.scenarios)
        if ref is None or full is None:
            print(f"{year}: reference or some of the {a.scenarios} scenarios missing, skipped")
            continue
        fcs = {"persist_2d": ref.shift(48, freq="h").reindex(ref.index),
               "persist_7d": ref.shift(168, freq="h").reindex(ref.index),
               "fc": _mef(year, BASE + "_fc").reindex(ref.index),
               f"ens{a.scenarios}_mean": full["mean"].reindex(ref.index),
               f"ens{a.scenarios}_median": full["median"].reindex(ref.index)}
        half = ensemble(year, a.scenarios // 2)
        fcs[f"ens{a.scenarios // 2}_mean"] = half["mean"].reindex(ref.index)
        df = pd.DataFrame({"actual": ref, **fcs}).dropna()
        day = df.index.tz_convert(BRU).tz_localize(None).normalize()
        for v in fcs:
            e = df[v] - df["actual"]
            sp = df.groupby(day).apply(lambda g: g[v].corr(g["actual"], method="spearman")).mean()
            rows.append({"year": year, "variant": v, "hours": len(df), "mean_actual": df["actual"].mean(),
                         "mean_forecast": df[v].mean(), "mae": e.abs().mean(), "bias": e.mean(),
                         "pearson_r": df[v].corr(df["actual"]), "within_day_spearman": sp})
        long = pd.concat([pd.DataFrame({"target": "mef", "variant": v, "timestamp": df.index, "day": day,
                                        "actual": df["actual"].to_numpy(), "q0.5": df[v].to_numpy()})
                          for v in fcs], ignore_index=True)
        for k in (4, 8):
            s, _ = captured(long, k)
            cap_rows.append(s.assign(year=year))
    if not rows:
        return
    out = pd.DataFrame(rows)
    cap = pd.concat(cap_rows).pivot_table(index=["year", "variant"], columns="k", values="captured_pct")
    cap.columns = [f"captured_k{k}_pct" for k in cap.columns]
    out = out.merge(cap.reset_index(), on=["year", "variant"], how="left")
    out.to_csv(out_file, index=False, float_format="%.4g")
    with pd.option_context("display.width", 200):
        print(out.set_index(["year", "variant"]).round(2).to_string())
    ens = f"ens{a.scenarios}_mean"
    print("\npre-registered rule: ensemble k=4 >= better persistence + 20 points, both years")
    passes = []
    for year, g in out.groupby("year"):
        g = g.set_index("variant")["captured_k4_pct"]
        best = max(g["persist_2d"], g["persist_7d"])
        gap = g[ens] - best
        conv = abs(g[ens] - g[f"ens{a.scenarios // 2}_mean"])
        passes.append(gap >= 20)
        print(f"  {year}: ensemble {g[ens]:.1f} %, best persistence {best:.1f} %, gap {gap:+.1f} points "
              f"({'pass' if gap >= 20 else 'fail'}); first-half vs full {conv:.1f} points"
              f"{' (> 3: not converged)' if conv > 3 else ''}")
    print("VERDICT:", "usable" if len(passes) == 2 and all(passes) else "not usable -> item 5 closed with option 1")
    print(f"saved {out_file.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("year", type=int)
    r.add_argument("--scenarios", type=int, default=S_DEFAULT)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--anchored", action="store_true", help="plan A3: anchored day-ahead model (ensemble_dam/)")
    sc = sub.add_parser("score")
    sc.add_argument("--scenarios", type=int, default=S_DEFAULT)
    ref_arg(sc)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_score(a)


if __name__ == "__main__":
    main()

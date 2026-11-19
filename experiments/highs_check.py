"""Check: does Julian's MPC give the same results on HiGHS as on Gurobi?

Meeting with Julian, 19 Nov: run the MPC without Gurobi, so the WLS licence (2 machines on
Lyra) stops capping the fleet. fleet_harness.highs_backend runs his unchanged mpc_ems.py on
HiGHS. This runs house 0 (2023, realistic, real price, 1 thread) on both solvers side by side
for the first DAYS days and compares:
  - KPIs (opex, discomfort, forced charging, ...) and offtake;
  - per-step decisions: grid kW and each flexible asset's kW;
  - solver outcome per step: time-limit hits, non-optimal steps, solve times, wall time.

Run from the repo root:
    python -u -m experiments.highs_check [--days 7] [--year 2023] [--house 0] [--name highs_check]
Output: results/mpc_runs/<name>_{kpis,solves,decisions}.csv

Pass bar (temp_phase5_log.md): opex within 0.1 %, no step outside {optimal, time limit},
time-limit hits reported. Gurobi broke ties differently between 4 and 1 threads
(thread_check), so identical setpoints are not expected; KPIs are the test.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from fleet_harness.mpc_runner import calibration_year, get_calibration, run_isolated

OUT = Path(__file__).resolve().parent.parent / "results" / "mpc_runs"
SOLVERS = ["gurobi", "highs"]
OPTIMAL, TIME_LIMIT = 2, 9


def job(args):
    solver, house, days, year = args
    t0 = time.perf_counter()
    result = run_isolated(house, days=days, year=year, solver=solver, gurobi_threads=1)
    result["wall_s"] = time.perf_counter() - t0
    return result


def solve_summary(solves, wall_s):
    s, t = solves["status"], solves["runtime_s"]
    return {
        "solves": len(s),
        "optimal": int((s == OPTIMAL).sum()),
        "time_limit": int((s == TIME_LIMIT).sum()),
        "other_status": int((~s.isin([OPTIMAL, TIME_LIMIT])).sum()),
        "runtime_mean_s": round(t.mean(), 4),
        "runtime_p50_s": round(t.median(), 4),
        "runtime_p99_s": round(t.quantile(0.99), 4),
        "runtime_max_s": round(t.max(), 4),
        "runtime_total_s": round(t.sum(), 1),
        "wall_s": round(wall_s, 1),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--year", type=int, default=2023)
    p.add_argument("--house", type=int, default=0)
    p.add_argument("--name", default="highs_check")
    args = p.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    get_calibration(args.house, "realistic", year=args.year)  # cached before workers start
    print(f"house {args.house} | {args.year} (calibration {calibration_year('realistic', args.year)}) "
          f"| {args.days} days | solvers {SOLVERS} in parallel, 1 thread each\n", flush=True)

    jobs = [(s, args.house, args.days, args.year) for s in SOLVERS]
    with ProcessPoolExecutor(max_workers=len(SOLVERS), max_tasks_per_child=1) as pool:
        results = dict(zip(SOLVERS, pool.map(job, jobs)))
    g, h = results["gurobi"], results["highs"]

    kpis = pd.DataFrame({s: results[s]["kpis"] for s in SOLVERS})
    for s in SOLVERS:
        grid = results[s]["power"]["PublicGrid_0"]
        kpis.loc["offtake_kwh", s] = np.clip(grid, 0, None).sum() * results[s]["time_step_h"]
    kpis["diff"] = kpis["highs"] - kpis["gurobi"]
    kpis["rel_diff_%"] = 100 * kpis["diff"] / kpis["gurobi"].abs().replace(0, np.nan)
    print("KPIs")
    print(kpis.to_string(float_format=lambda x: f"{x:.4f}"), "\n")

    solves = pd.DataFrame({s: solve_summary(results[s]["solves"], results[s]["wall_s"]) for s in SOLVERS})
    print("Solves")
    print(solves.to_string(), "\n")

    rows = {}
    for col in g["power"].columns:
        if col not in h["power"].columns:
            continue
        d = (h["power"][col] - g["power"][col]).abs()
        rows[col] = {
            "steps_differ_gt_1W": int((d > 1e-3).sum()),
            "steps": len(d),
            "max_abs_diff_kw": round(d.max(), 4),
            "mean_abs_diff_kw": round(d.mean(), 5),
            "energy_gurobi_kwh": round(g["power"][col].sum() * g["time_step_h"], 3),
            "energy_highs_kwh": round(h["power"][col].sum() * h["time_step_h"], 3),
        }
    decisions = pd.DataFrame(rows).T
    print("Per-step power (kW), HiGHS vs Gurobi")
    print(decisions.to_string(), "\n")

    opex_rel = abs(kpis.loc["opex", "rel_diff_%"])
    ok = opex_rel <= 0.1 and solves.loc["other_status", "highs"] == 0
    print(f"opex difference {opex_rel:.4f} % | HiGHS non-optimal/non-time-limit steps "
          f"{solves.loc['other_status', 'highs']} | HiGHS time-limit hits {solves.loc['time_limit', 'highs']}")
    print("RESULT:", "PASS" if ok else "FAIL (see pass bar in the docstring)")

    kpis.to_csv(OUT / f"{args.name}_kpis.csv")
    solves.to_csv(OUT / f"{args.name}_solves.csv")
    decisions.to_csv(OUT / f"{args.name}_decisions.csv")
    print(f"\nsaved {OUT / (args.name + '_kpis.csv')}, _solves.csv, _decisions.csv")


if __name__ == "__main__":
    main()

"""Compare a HiGHS fleet run with the Gurobi run of the same houses, house by house.

The HiGHS test on Lyra (temp_phase5_log.md §1.6) runs the 20 houses of the stratified train
group for the full year 2023 with --solver highs; the Phase 2 baseline already holds the same
houses run with Gurobi (same year, mode, 1 thread, same node type). This reads both folders'
house_{n}.json and reports, per house and in total:
  - KPIs: opex, day_ahead, discomfort, forced EV charging, offtake;
  - solves: optimal / time limit / other, mean and max solve time;
  - wall time per house-year (elapsed_s) and the HiGHS / Gurobi ratio.

Run (Lyra or laptop, from the repo root):
    python -m experiments.highs_fleet_compare results/fleet/baseline_realistic_2023 \
        results/fleet/highs_test20_2023 [--out results/fleet/highs_test20_2023/compare.csv]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

KPIS = ["opex", "day_ahead", "discomfort", "forced_charged_energy"]


def load(folder):
    rows = {}
    for path in sorted(Path(folder).glob("house_*.json")):
        meta = json.loads(path.read_text())
        row = {k: meta["kpis"][k] for k in KPIS}
        row["offtake_kwh"] = meta["energy_kwh"]["offtake_kwh"]
        row.update({f"s_{k}": v for k, v in meta["solves"].items()})
        row["wall_min"] = meta["elapsed_s"] / 60
        row["solver"] = meta.get("solver", "gurobi")
        row["host"] = meta.get("host", "")
        row["n_steps"] = meta.get("n_steps")
        rows[meta["house"]] = row
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("gurobi_dir", type=Path)
    p.add_argument("highs_dir", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    g, h = load(args.gurobi_dir), load(args.highs_dir)
    houses = h.index.intersection(g.index)
    if len(houses) == 0:
        raise SystemExit("no house in both folders")
    g, h = g.loc[houses], h.loc[houses]
    bad_steps = h["n_steps"] != g["n_steps"]
    if bad_steps.any():
        raise SystemExit(f"different run lengths for houses {list(houses[bad_steps])}: compare full-year runs only")

    t = pd.DataFrame(index=houses)
    for k in KPIS + ["offtake_kwh"]:
        t[f"{k}_gurobi"] = g[k]
        t[f"{k}_highs"] = h[k]
        t[f"{k}_diff"] = h[k] - g[k]
    t["opex_rel_diff_%"] = 100 * t["opex_diff"] / g["opex"].abs()
    t["time_limit_highs"] = h["s_n_time_limit"]
    t["other_highs"] = h["s_n_other"] + h["s_n_mem_limit"]
    t["solve_mean_s_gurobi"] = g["s_runtime_mean_s"]
    t["solve_mean_s_highs"] = h["s_runtime_mean_s"]
    t["solve_max_s_highs"] = h["s_runtime_max_s"]
    t["wall_min_gurobi"] = g["wall_min"]
    t["wall_min_highs"] = h["wall_min"]
    t["wall_ratio"] = h["wall_min"] / g["wall_min"]

    show = ["opex_gurobi", "opex_highs", "opex_rel_diff_%", "discomfort_diff",
            "forced_charged_energy_diff", "offtake_kwh_diff", "time_limit_highs", "other_highs",
            "solve_mean_s_gurobi", "solve_mean_s_highs", "solve_max_s_highs",
            "wall_min_gurobi", "wall_min_highs", "wall_ratio"]
    pd.set_option("display.width", 250)
    print(f"{len(houses)} houses in both folders (HiGHS folder has {len(load(args.highs_dir))})\n")
    print(t[show].to_string(float_format=lambda x: f"{x:.4g}"), "\n")

    tot = {
        "opex_total_gurobi": g["opex"].sum(),
        "opex_total_highs": h["opex"].sum(),
        "opex_total_rel_diff_%": 100 * (h["opex"].sum() - g["opex"].sum()) / abs(g["opex"].sum()),
        "opex_max_abs_rel_diff_%": t["opex_rel_diff_%"].abs().max(),
        "discomfort_total_gurobi": g["discomfort"].sum(),
        "discomfort_total_highs": h["discomfort"].sum(),
        "discomfort_max_abs_diff_Kh": t["discomfort_diff"].abs().max(),
        "offtake_total_rel_diff_%": 100 * (h["offtake_kwh"].sum() - g["offtake_kwh"].sum()) / g["offtake_kwh"].sum(),
        "time_limit_steps_highs": int(h["s_n_time_limit"].sum()),
        "other_steps_highs": int(t["other_highs"].sum()),
        "wall_min_mean_gurobi": g["wall_min"].mean(),
        "wall_min_mean_highs": h["wall_min"].mean(),
        "wall_min_max_highs": h["wall_min"].max(),
        "wall_ratio_mean": t["wall_ratio"].mean(),
        "wall_ratio_total": h["wall_min"].sum() / g["wall_min"].sum(),
    }
    print("Totals")
    for k, v in tot.items():
        print(f"  {k:30s} {v:.4f}" if isinstance(v, float) else f"  {k:30s} {v}")

    ok = tot["opex_max_abs_rel_diff_%"] <= 0.1 and tot["other_steps_highs"] == 0
    print("\nRESULT:", "PASS" if ok else "FAIL",
          "(bar: every house's opex within 0.1 %, no step outside optimal/time limit)")

    out = args.out or args.highs_dir / "compare_vs_gurobi.csv"
    t.to_csv(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

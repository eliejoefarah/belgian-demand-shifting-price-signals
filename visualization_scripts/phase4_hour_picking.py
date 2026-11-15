"""Phase 4: does the forecast pick the right hours? (temp_phase4_log.md §16)

Metric ("share of the best possible reduction captured"): per delivery day, take the k hours
with the lowest forecast median and compare their mean actual value with the day's mean;
divide the sum over days by the same quantity for the k truly lowest hours (perfect foresight).
Same common sample as the MAE table (hours where all variants exist); days with a constant
actual series are skipped.

(a) one example day: actual gas generation vs the Chronos-2 forecast (median, P10-P90),
    the 4 hours the forecast picks and the 4 truly lowest hours;
(b) share captured, k = 4, per target and forecast variant.

Run from the repo root:  python -m visualization_scripts.phase4_hour_picking [--day 2023-MM-DD] [--k 4]
Output: results/phase4/hour_picking.png and results/phase4/hour_picking_captured.csv (k = 4 and 8)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from visualization_scripts.style import GRID, INK, MUTED, SERIES, apply_style, plt, tidy

OUT = Path("results/phase4")
VARIANTS = {"chronos_cov": "Chronos-2, with TSO covariates", "chronos_nocov": "Chronos-2, no covariates",
            "persist_2d": "same hour 2 days earlier", "persist_7d": "same hour 7 days earlier"}
TARGETS = {"gas_mw": "Gas generation", "gas_share": "Gas share", "mef": "Marginal emission factor",
           "merit_demand_mw": "Demand on the merit units"}


def common_sample(d: pd.DataFrame) -> pd.DataFrame:
    n = d.groupby(["target", "timestamp"])["variant"].nunique()
    full = n[n == d["variant"].nunique()].index
    return d.set_index(["target", "timestamp"]).loc[full].reset_index()


def day_capture(g: pd.DataFrame, k: int):
    a, f = g["actual"].to_numpy(), g["q0.5"].to_numpy()
    if np.ptp(a) == 0:
        return None
    m = a.mean()
    return m - a[np.argsort(f, kind="stable")[:k]].mean(), m - np.sort(a)[:k].mean()


def captured(d: pd.DataFrame, k: int) -> pd.DataFrame:
    rows = []
    for (t, v, day), g in d.groupby(["target", "variant", "day"]):
        c = day_capture(g, k)
        if c is not None:
            rows.append((t, v, day, *c))
    r = pd.DataFrame(rows, columns=["target", "variant", "day", "gain", "best"])
    s = r.groupby(["target", "variant"])[["gain", "best"]].sum()
    s["captured_pct"] = 100 * s["gain"] / s["best"]
    s["k"] = k
    return s.reset_index(), r


def pick_example(per_day: pd.DataFrame, overall: float) -> str:
    """A 2023 day whose capture is close to the overall value and whose actual range is large."""
    x = per_day[(per_day.target == "gas_mw") & (per_day.variant == "chronos_cov") & per_day.day.str.startswith("2023")]
    x = x.assign(pct=100 * x.gain / x.best)
    x = x[(x.pct - overall).abs() < 3]
    return x.sort_values("best", ascending=False)["day"].iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=None)
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    d = common_sample(pd.read_parquet(OUT / "backtest_forecasts.parquet"))
    tables = {k: captured(d, k) for k in sorted({args.k, 4, 8})}
    pd.concat([t for t, _ in tables.values()]).to_csv(OUT / "hour_picking_captured.csv", index=False)
    cap, per_day = tables[args.k]
    overall = cap.set_index(["target", "variant"]).loc[("gas_mw", "chronos_cov"), "captured_pct"]
    day = args.day or pick_example(per_day, overall)

    apply_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.05, 1]})

    # (a) example day
    g = d[(d.target == "gas_mw") & (d.variant == "chronos_cov") & (d.day == day)].sort_values("timestamp")
    hour = g["timestamp"].dt.tz_convert("Europe/Brussels").dt.hour.to_numpy()
    a, f = g["actual"].to_numpy(), g["q0.5"].to_numpy()
    picked, best = np.argsort(f, kind="stable")[:args.k], np.argsort(a, kind="stable")[:args.k]
    for i in picked:
        ax.axvspan(hour[i] - 0.5, hour[i] + 0.5, color=GRID, zorder=0, lw=0)
    ax.fill_between(hour, g["q0.1"], g["q0.9"], color=SERIES[0], alpha=0.15, lw=0, label="forecast P10–P90")
    ax.plot(hour, f, color=SERIES[0], ls="--", lw=2, label="forecast (median)")
    ax.plot(hour, a, color=INK, lw=2, label="actual")
    ax.plot(hour[best], a[best], "o", ms=8, color=INK, mec="#fcfcfb", mew=2, ls="none",
            label=f"{args.k} truly lowest hours")
    ax.plot([], [], "s", ms=10, color=GRID, label=f"{args.k} hours picked by the forecast")
    c = day_capture(g, args.k)
    ax.set_title(f"(a) Gas generation, {day}: forecast picks get {100 * c[0] / c[1]:.0f} % of the best",
                 loc="left", color=INK)
    ax.set_xlabel("Hour of the day (Brussels)")
    ax.set_ylabel("Gas generation [MW]")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(-0.5, hour.max() + 0.5)
    ax.legend(frameon=False, fontsize=8, loc="best")
    tidy(ax)

    # (b) captured share, grouped horizontal bars
    tg = list(TARGETS)[::-1]
    h = 0.19
    for j, (v, lab) in enumerate(VARIANTS.items()):
        vals = cap.set_index(["target", "variant"])["captured_pct"]
        y = np.arange(len(tg)) + (1.5 - j) * (h + 0.02)
        x = [vals.loc[(t, v)] for t in tg]
        bx.barh(y, x, height=h, color=SERIES[j], label=lab)
        for yi, xi in zip(y, x):
            bx.text(xi + 1, yi, f"{xi:.0f}", va="center", fontsize=7, color=MUTED)
    bx.set_yticks(range(len(tg)), [TARGETS[t] for t in tg])
    bx.set_xlim(0, 100)
    bx.set_xlabel(f"Share of the best possible reduction captured [%], {args.k} hours per day")
    bx.set_title("(b) All delivery days 2022–23", loc="left", color=INK)
    fig.legend(*bx.get_legend_handles_labels(), frameon=False, fontsize=8, ncol=4, loc="outside lower right")
    tidy(bx)
    bx.grid(axis="y", visible=False)

    out = OUT / "hour_picking.png"
    fig.savefig(out, dpi=200)
    print(f"example day {day}; saved {out} and {OUT / 'hour_picking_captured.csv'}")
    print(cap.pivot(index="target", columns="variant", values="captured_pct").round(1))


if __name__ == "__main__":
    main()

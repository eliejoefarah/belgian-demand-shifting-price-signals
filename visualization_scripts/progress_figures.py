"""Phase 1-2 figures for the progress update (temp_phase1_log.md, temp_phase2_log.md).

    python -m visualization_scripts.progress_figures [--out results/progress_figures]

Reads only saved results:
  results/mpc_runs/benchmark_full_plugged.csv           -> p1_benchmark.png
  results/mpc_runs/house0_2023_realistic_{real_price,flat_signal}.pkl
                                                         -> p1_house0_week.png
  results/fleet/baseline_realistic_{2022,2023}/summary.csv
                                                         -> p2_fleet_strata.png, p2_walltime.png
  results/fleet/baseline_realistic_2023/house_422{.json,_attributes.parquet} -> p2_discomfort_day.png, p2_discomfort_zoom.png
Encoding: ink / muted for neutral reference series, slot 1 (blue) for the run on the real
price; years as two shades of ink with different markers (no categorical slot reused, so
blue/orange keep their meaning from the Phase 3 figures).
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from visualization_scripts.style import GRID, INK, MUTED, SERIES, apply_style, plt, tidy

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "mpc_runs"
FLEET = ROOT / "results" / "fleet"


def title(fig, main, sub, width=125):
    import textwrap
    sub = "\n".join(textwrap.wrap(sub, width))
    h = fig.get_figheight()
    band = 0.45 + 0.17 * (sub.count("\n") + 1) if sub else 0.4     # no subtitle: title only
    fig.tight_layout(rect=(0, 0, 1, 1 - band / h))
    fig.text(0.01, 1 - 0.12 / h, main, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.text(0.01, 1 - 0.42 / h, sub, ha="left", va="top", fontsize=8.5, color=MUTED, linespacing=1.3)


def save(fig, out, name):
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / name}")


def step_discomfort(t0, t1, band, dt=0.25):
    """Kh below `band` on one step, temperature linear from t0 to t1 (Julian's PhD eq. 7.21)."""
    d0, d1 = band - t0, band - t1
    if d0 <= 0 and d1 <= 0:
        return 0.0
    if d0 >= 0 and d1 >= 0:
        return (d0 + d1) / 2 * dt
    pos, neg = (d0, d1) if d0 > 0 else (d1, d0)
    return pos * pos / (pos - neg) / 2 * dt


def discomfort_steps(att):
    """Per-step discomfort, Kh. Row i is stamped at the END of step i (state + band in force during it).
    kpi:      Julian's KPI (PhD eqs. 7.20-7.21; custom_classes.calculate_kpi uses get_comfort_dt(utc_datetime - time_step)),
              i.e. step i scored against the band of the step BEFORE (row i-1).
    in_force: same formula, scored against the band in force during step i (row i)."""
    T = att["EnergyPlus_0.zn0_temp"].to_numpy()
    lo = att["EnergyPlus_0.cur_t_low"].to_numpy()
    up = att["EnergyPlus_0.cur_t_up"].to_numpy()
    k, f = np.zeros(len(T)), np.zeros(len(T))
    for i in range(1, len(T)):
        k[i] = step_discomfort(T[i - 1], T[i], lo[i - 1]) + step_discomfort(-T[i - 1], -T[i], -up[i - 1])
        f[i] = step_discomfort(T[i - 1], T[i], lo[i]) + step_discomfort(-T[i - 1], -T[i], -up[i])
    return pd.DataFrame({"kpi": k, "in_force": f}, index=att.index)


def fig_discomfort_day(out, house=422, year=2023, day="2023-02-22"):
    att = pd.read_parquet(FLEET / f"baseline_realistic_{year}" / f"house_{house}_attributes.parquet")
    kpi = json.load(open(FLEET / f"baseline_realistic_{year}" / f"house_{house}.json"))["kpis"]["discomfort"]
    k = discomfort_steps(att)
    assert abs(k.kpi.sum() - kpi) < 1e-6, (k.kpi.sum(), kpi)  # reproduces the saved KPI exactly
    yr = k.sum()
    att.index = k.index = att.index.tz_convert("Europe/Brussels").tz_localize(None)
    step = pd.Timedelta(minutes=15)
    start, end = pd.Timestamp(day), pd.Timestamp(day) + pd.Timedelta(days=1)
    a = att.loc[start - step:end + step]
    kd = k.loc[start + step:end]
    T = a["EnergyPlus_0.zn0_temp"]
    # band in force during the step that ENDS at each stamp -> draw it from the step start
    lo = a["EnergyPlus_0.cur_t_low"].shift(-1).dropna()
    up = a["EnergyPlus_0.cur_t_up"].shift(-1).dropna()
    crit = "#D03B3B"
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1.1]))
    ax.fill_between(lo.index, lo, up.clip(upper=26), step="post", color=SERIES[2], alpha=0.12, lw=0)
    ax.step(lo.index, lo, where="post", color=SERIES[2], lw=1.6, label="comfort band in force (lower / upper bound)")
    ax.step(up.index, up.clip(upper=26), where="post", color=SERIES[2], lw=1.0, ls="--")
    # what the KPI counts: temperature (linear over the step) below the band of the step BEFORE
    Tv, lov = a["EnergyPlus_0.zn0_temp"].to_numpy(), a["EnergyPlus_0.cur_t_low"].to_numpy()
    for i in range(1, len(a)):
        xs = pd.date_range(a.index[i - 1], a.index[i], periods=20)
        ts = np.linspace(Tv[i - 1], Tv[i], 20)
        ax.fill_between(xs, ts, np.maximum(ts, lov[i - 1]), color=crit, alpha=0.8, lw=0)
    ax.plot(T.index, T, color=SERIES[0], lw=2, label="indoor temperature")
    ax.fill_between([], [], color=crit, alpha=0.8, label="counted by the KPI (vs the band of the step before)")
    ax.set_ylabel("°C")
    ax.set_ylim(4, 26)
    ax.annotate("absent: band 5 °C, house free to cool", (start + pd.Timedelta(hours=13), 5.4),
                fontsize=7, color=MUTED, ha="center")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    tidy(ax)
    x = kd.index - step / 2
    bx.bar(x, kd.kpi, width=pd.Timedelta(minutes=13), color=crit, lw=0,
           label=f"Julian's KPI (day {kd.kpi.sum():.2f} Kh, year {yr.kpi:.1f} Kh)")
    bx.bar(x, kd.in_force, width=pd.Timedelta(minutes=7), color=INK, lw=0,
           label=f"vs band in force (day {kd.in_force.sum():.2f} Kh, year {yr.in_force:.1f} Kh)")
    for col in ("kpi", "in_force"):
        for t, v in kd[col].sort_values(ascending=False).head(3).items():
            bx.annotate(f"{t - step:%H:%M}", (t - step / 2, v), xytext=(0, 2), textcoords="offset points",
                        fontsize=6.5, ha="center", va="bottom", color=MUTED)
    bx.set_ylabel("Kh per\n15-min step")
    bx.set_ylim(0, kd.max().max() * 1.25)
    bx.set_xlim(start, end)
    bx.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    bx.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.36, 1.0))
    tidy(bx)
    title(fig, f"House {house}, {pd.Timestamp(day):%a %d %b %Y}: the KPI counts the drops after people leave", "")
    save(fig, out, "p2_discomfort_day.png")


def fig_discomfort_zoom(out, house=422, year=2023, t0="2023-02-22 06:30", t1="2023-02-22 08:30"):
    """Zoom of fig_discomfort_day: one arrival (07:00) and one departure (08:00), both bands drawn."""
    att = pd.read_parquet(FLEET / f"baseline_realistic_{year}" / f"house_{house}_attributes.parquet")
    att.index = att.index.tz_convert("Europe/Brussels").tz_localize(None)
    step = pd.Timedelta(minutes=15)
    a = att.loc[pd.Timestamp(t0):pd.Timestamp(t1) + step]
    T, lo = a["EnergyPlus_0.zn0_temp"].to_numpy(), a["EnergyPlus_0.cur_t_low"].to_numpy()
    x = a.index
    crit = "#D03B3B"
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    # band in force during step i (row i) drawn from the step start; band the KPI uses (row i-1) over the same step
    for i in range(1, len(a)):
        xs = pd.date_range(x[i - 1], x[i], periods=30)
        ts = np.linspace(T[i - 1], T[i], 30)
        ax.fill_between(xs, ts, np.maximum(ts, lo[i - 1]), color=crit, alpha=0.75, lw=0)
        ax.fill_between(xs, ts, np.maximum(ts, lo[i]), color=INK, alpha=0.75, lw=0)
        ax.plot([x[i - 1], x[i]], [lo[i - 1]] * 2, color=crit, lw=1.4, ls=(0, (2, 1.5)))
        ax.plot([x[i - 1], x[i]], [lo[i]] * 2, color=SERIES[2], lw=2)
        if i > 1 and lo[i] != lo[i - 1]:
            ax.plot([x[i - 1]] * 2, [lo[i - 1], lo[i]], color=SERIES[2], lw=2)
    ax.plot(x, T, color=SERIES[0], lw=2.2, marker="o", ms=3.5, label="indoor temperature")
    ax.plot([], [], color=SERIES[2], lw=2, label="lower bound in force")
    ax.plot([], [], color=crit, lw=1.4, ls=(0, (2, 1.5)), label="bound the KPI uses (step before)")
    ax.fill_between([], [], color=crit, alpha=0.75, label="counted by the KPI")
    ax.fill_between([], [], color=INK, alpha=0.75, label="really below the bound, not counted")
    ax.annotate("07:00 people get up\nhouse 0.4 K short\nKPI: 0 Kh", (pd.Timestamp("2023-02-22 07:07"), 18.95),
                xytext=(pd.Timestamp("2023-02-22 06:33"), 19.55), fontsize=7, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate("08:00 people leave\nband drops to 5 °C\nKPI: 0.21 Kh", (pd.Timestamp("2023-02-22 08:07"), 18.9),
                xytext=(pd.Timestamp("2023-02-22 08:13"), 19.55), fontsize=7, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_ylim(15, 20.4)
    ax.set_xlim(x[0], x[-2] + step * 0.6)
    ax.set_ylabel("°C")
    ax.xaxis.set_major_locator(plt.matplotlib.dates.MinuteLocator(byminute=[0, 30]))
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax.legend(frameon=False, fontsize=6.8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    tidy(ax)
    fig.tight_layout()
    save(fig, out, "p2_discomfort_zoom.png")


def fig_benchmark(out):
    b = pd.read_csv(RUNS / "benchmark_full_plugged.csv")
    one = b[b.threads_per_solve == 1].groupby("workers", as_index=False)["house_years_per_hour"].mean()  # 2 runs at 10
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(one.workers, one.house_years_per_hour, color=SERIES[0], marker="o", lw=2, label="1 Gurobi thread per house")
    four = b[b.threads_per_solve == 4]
    ax.scatter(four.workers, four.house_years_per_hour, color=MUTED, marker="s", s=40, zorder=3,
               label="4 Gurobi threads per house")
    pick = one[one.workers == 10].iloc[0]
    ax.annotate(f"adopted: 10 workers x 1 thread\n~{pick.house_years_per_hour:.1f} house-years/h (mean of 2 runs)",
                (pick.workers, pick.house_years_per_hour), xytext=(10, -75), textcoords="offset points",
                fontsize=7.5, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("parallel workers (houses at once)")
    ax.set_ylabel("house-years per hour")
    ax.set_ylim(bottom=0)
    tidy(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    title(fig, "Laptop throughput levels off at ~9.5 house-years per hour",
          "Julian's MPC, one January week per house; 15 W laptop CPU, ~0.56 GB per worker", width=95)
    save(fig, out, "p1_benchmark.png")


def fig_house0(out, start="2023-01-16", days=4):
    runs = {k: pickle.load(open(RUNS / f"house0_2023_realistic_{k}.pkl", "rb")) for k in ("real_price", "flat_signal")}
    sig = pd.read_csv(RUNS / "house0_2023_realistic_real_price_signal.csv", parse_dates=["datetime"]).set_index("datetime")
    t0 = pd.Timestamp(start, tz="Europe/Brussels")
    t1 = t0 + pd.Timedelta(days=days)

    def window(s):
        idx = pd.DatetimeIndex(s.index)
        idx = idx.tz_localize("UTC") if idx.tz is None else idx
        s = pd.Series(np.asarray(s), index=idx.tz_convert("Europe/Brussels"))
        return s[(s.index >= t0) & (s.index < t1)]

    price = window(sig["day_ahead_price_eur_per_kwh"]) * 1000
    flat_sig = pd.read_csv(RUNS / "house0_2023_realistic_flat_signal_signal.csv",
                           parse_dates=["datetime"]).set_index("datetime")
    flat = window(flat_sig["control_signal"]) * 1000          # what the flat-signal run planned on
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.6]})
    a1.step(price.index, price.values, where="post", color=SERIES[0], lw=1.5, label="real day-ahead price")
    a1.step(flat.index, flat.values, where="post", color=MUTED, ls=":", lw=1.8,
            label=f"flat signal ({flat.mean():.0f} EUR/MWh, mean of the price file)")
    a1.set_ylabel("signal\nEUR/MWh")
    a1.set_ylim(min(price.min(), flat.min()) * 0.85, max(price.max(), flat.max()) * 1.35)   # headroom for the legend
    a1.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    tidy(a1)
    for k, st in (("flat_signal", dict(color=MUTED, ls="--", lw=1.2, label="MPC on a flat signal (same bill)")),
                  ("real_price", dict(color=SERIES[0], ls="-", lw=1.5, label="MPC on the real day-ahead price"))):
        p = window(runs[k]["power"]["PublicGrid_0"]).clip(lower=0).resample("1h").mean()
        a2.step(p.index, p.values, where="post", **st)
    a2.set_ylabel("grid offtake (kW,\nhourly mean)")
    tidy(a2)
    a2.legend(frameon=False, fontsize=7.5, loc="upper right")
    title(fig, "Following the price moves house 0's load into the cheap hours",
          f"House 0, realistic MPC, {start} + {days} days. Full year 2023: offtake 8675 vs 8438 kWh, "
          "opex -1927 vs -1986 EUR, discomfort 3.1 vs 5.7 Kh (real price vs flat)", width=110)
    save(fig, out, "p1_house0_week.png")


def fleet():
    return pd.concat([pd.read_csv(FLEET / f"baseline_realistic_{y}" / "summary.csv").assign(year=y) for y in (2022, 2023)],
                     ignore_index=True)


def fig_strata(out):
    s = fleet()
    g = s.groupby(["stratum", "year"])["energy_kwh.offtake_kwh"].mean().unstack("year")
    n = s[s.year == 2023].groupby("stratum").size()
    g = g.loc[n.sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(g))
    for i, st in enumerate(g.index):
        ax.plot([g.loc[st].min(), g.loc[st].max()], [i, i], color=GRID, lw=3, zorder=1)
    ax.scatter(g[2022], y, color=MUTED, marker="o", s=45, zorder=3, label="2022 (training year)")
    ax.scatter(g[2023], y, color=INK, marker="D", s=40, zorder=3, label="2023 (test year)")
    ax.set_yticks(y, [f"{st}  (n = {n[st]})" for st in g.index], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("mean annual grid offtake per house (kWh)")
    ax.set_xlim(left=0)
    tidy(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    tot = s.groupby("year")["energy_kwh.offtake_kwh"].sum() / 1e6
    title(fig, "Fleet baseline: 500 houses x 2 years on Julian's MPC (real price)",
          f"Strata = heating x EV x PV. Fleet offtake {tot[2022]:.2f} GWh (2022) and {tot[2023]:.2f} GWh (2023); "
          "2022 has fewer EV sessions (data start Feb-Apr 2022)", width=110)
    save(fig, out, "p2_fleet_strata.png")


def fig_walltime(out):
    s = fleet()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bins = np.logspace(np.log10(5), np.log10(1000), 45)
    for yr, st in ((2022, dict(color=MUTED, alpha=0.55)), (2023, dict(color=INK, alpha=0.55))):
        m = s.loc[s.year == yr, "elapsed_s"] / 60
        ax.hist(m, bins=bins, label=f"{yr}: median {m.median():.0f} min", histtype="stepfilled", **st)
    ax.set_xscale("log")
    slow = s.sort_values("elapsed_s", ascending=False).iloc[0]
    ax.annotate(f"house {int(slow.house)} ({int(slow.year)}): {slow.elapsed_s / 3600:.1f} h,\n98 % in Gurobi, cause unexplained",
                (slow.elapsed_s / 60, 1), xytext=(-170, 40), textcoords="offset points", fontsize=7.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("wall time per house-year (minutes, log scale)")
    ax.set_ylabel("houses")
    tidy(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    title(fig, "Run time per house on CÉCI Lyra: one extreme outlier",
          "2 tasks x 20 workers (Gurobi licence: 2 machines at once); solver time-limit hits ~0.003 % of steps", width=110)
    save(fig, out, "p2_walltime.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "progress_figures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    fig_benchmark(out)
    fig_house0(out)
    fig_strata(out)
    fig_walltime(out)
    fig_discomfort_day(out)
    fig_discomfort_zoom(out)


if __name__ == "__main__":
    main()

"""Charts for the progress deck (presentations/2026-11-19_julian_update) that used to be drawn inside
the slides: every chart is now computed here from result files or tracked code and saved as an image.

    python -m visualization_scripts.deck_figures [--out results/deck_figures]

  deck_response_shares.png  price_signals.response_shares (ENTSO-E data, temp_phase3_log.md 5.31)
  deck_shortage_hours.png   results/phase3/base_load_variant_summary.csv (temp_phase3_log.md 5.64)
  deck_compute_limit.png    Lyra limits measured in temp_phase2_log.md 5.6 (constants below, with source)
  deck_timeline.png         PLAN.md timeline as of 18 Nov (dates below)
  deck_be_flows_vs_oet.png  Belgian net export per border, 2022-23: our 5-zone soft cap vs observed physical
                            flows (results/phase3/pypsa/*_hourly.csv, data/pypsa_inputs/*/flows_observed.csv,
                            same slack-hour filter as the G2 test) and the OET PyPSA-Eur backcast vs ENTSO-E
                            scheduled (results/phase3/oet_backcast_be_flows.csv, scripts/check_oet_backcast_be_flows.py)

Encoding: slot 1 blue = the main series, muted grey = the comparison series, ink for the second year
(as in progress_figures); status green for finished work, critical red for the submission/today marks.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals.pypsa_validation import BE_BORDERS, no_slack
from price_signals.response_shares import response_shares
from visualization_scripts.style import GRID, INK, MUTED, SERIES, apply_style, plt, tidy

ROOT = Path(__file__).resolve().parents[1]
GOOD, CRIT = "#0CA30C", "#D03B3B"

# Lyra limits (temp_phase2_log.md 5.6): Gurobi academic WLS licence = 2 machines at once, ulimit -u 300
# threads per node -> 2 tasks x 20 workers = 40 houses at once (line "Final layout: 2 tasks x 20 workers");
# cores: per-user limit 256, 24 per node -> 10 tasks x 24 = 240 houses at once (Lyra row of the HPC table).
LICENCE_HOUSES = 2 * 20
CORE_HOUSES = 10 * 24

# PLAN.md "Timeline" + status 18 Nov (Phases 0-4 done 2-17 Nov; Phase 5 starts after the PyPSA work).
TIMELINE = [  # label, start, end, colour
    ("Phases 0–4 (done)", "2026-11-02", "2026-11-17", GOOD),
    ("Phase 5: signal builder", "2026-11-19", "2026-12-11", SERIES[0]),
    ("Phase 6: fleet results", "2026-12-12", "2026-12-23", SERIES[0]),
    ("Phase 7: grid foresight", "2027-01-04", "2027-01-15", SERIES[0]),
    ("Literature review 2.5–2.8", "2026-11-10", "2026-12-01", MUTED),
    ("Writing and revisions", "2027-01-04", "2027-04-30", MUTED),
]
SUBMISSION = "2027-05-15"
TODAY = "2026-11-19"


def save(fig, out, name):
    fig.savefig(out / name, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / name}")


def fig_response_shares(out, year=2023):
    s = response_shares(year).drop(index="total")
    s = s.loc[["pumped storage", "net imports", "10 CCGTs", "small gas", "fixed large gas", "other", "nuclear"]]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    y = range(len(s))
    h = 0.38
    ax.barh([i - h / 2 for i in y], s["hourly"], height=h, color=SERIES[0], label="hour to hour")
    ax.barh([i + h / 2 for i in y], s["daily"], height=h, color=MUTED, label="day to day")
    for i, (a, b) in enumerate(zip(s["hourly"], s["daily"])):
        ax.text(max(a, 0) + 0.8, i - h / 2, f"{a:.0f}", va="center", fontsize=7, color=INK)
        ax.text(max(b, 0) + 0.8, i + h / 2, f"{b:.0f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(list(y), s.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"share of a residual-load change met (%), {year}", fontsize=8)
    ax.set_xlim(0, max(s.max()) * 1.15)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    tidy(ax)
    ax.grid(axis="y", visible=False)
    save(fig, out, "deck_response_shares.png")


def fig_shortage_hours(out):
    t = pd.read_csv(ROOT / "results" / "phase3" / "base_load_variant_summary.csv")
    p = t.pivot(index="dwellings", columns="year", values="shortage_hours_scenario")
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    x = range(len(p))
    w = 0.38
    for k, (year, colour) in enumerate(((2022, MUTED), (2023, INK))):
        xs = [i + (k - 0.5) * w for i in x]
        ax.bar(xs, p[year], width=w, color=colour, label=str(year))
        for xi, v in zip(xs, p[year]):
            ax.text(xi, v + 8, f"{v:.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(list(x), [f"{d // 1000:,}k" if d < 1_000_000 else f"{d // 1_000_000}M" for d in p.index])
    ax.set_xlabel("dwellings added (Phase 2 fleet load, scaled)", fontsize=8)
    ax.set_ylabel("hours the 10 CCGTs\ncannot cover (per year)", fontsize=8)
    ax.set_ylim(0, p.max().max() * 1.15)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    tidy(ax)
    ax.grid(axis="x", visible=False)
    save(fig, out, "deck_shortage_hours.png")


def fig_compute_limit(out):
    fig, ax = plt.subplots(figsize=(4.2, 1.9))
    labels = ["Gurobi licence\n(2 machines × 20 houses)", "cores on Lyra\n(10 nodes × 24)"]
    vals = [LICENCE_HOUSES, CORE_HOUSES]
    ax.barh(labels, vals, height=0.5, color=[SERIES[0], MUTED])
    for i, v in enumerate(vals):
        ax.text(v + 4, i, str(v), va="center", fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("houses simulated in parallel", fontsize=8)
    ax.set_xlim(0, CORE_HOUSES * 1.15)
    ax.tick_params(axis="y", labelsize=8)
    tidy(ax)
    ax.grid(axis="y", visible=False)
    save(fig, out, "deck_compute_limit.png")


def fig_timeline(out):
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    for i, (label, a, b, colour) in enumerate(TIMELINE):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ax.barh(i, b - a + pd.Timedelta(days=1), left=a, height=0.55, color=colour)
    sub = pd.Timestamp(SUBMISSION)
    ax.plot([sub], [len(TIMELINE) - 0.5], marker="o", color=CRIT, ms=7)
    ax.text(sub + pd.Timedelta(days=4), len(TIMELINE) - 0.5, "submission", va="center", fontsize=8, color=INK)
    ax.axvline(pd.Timestamp(TODAY), color=CRIT, ls="--", lw=1)
    ax.text(pd.Timestamp(TODAY), -0.85, "today", ha="center", fontsize=7.5, color=CRIT)
    ax.set_ylim(len(TIMELINE) - 0.1, -1.1)
    ax.set_yticks(range(len(TIMELINE)), [t[0] for t in TIMELINE], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(pd.Timestamp("2026-11-01"), pd.Timestamp("2027-06-01"))
    ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator())
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))
    tidy(ax)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    save(fig, out, "deck_timeline.png")


def our_be_net(year: int) -> pd.DataFrame:
    """BE net export (TWh, BE -> X > 0) per border + total: our cap7d_soft run vs observed physical flows,
    over the hours the G2 test uses (no slack)."""
    h = pd.read_csv(ROOT / "results" / "phase3" / "pypsa" / f"{year}_d10_floor_cost-main_pmax-cap7d_soft_link-0.99_hourly.csv",
                    index_col=0)
    o = pd.read_csv(ROOT / "data" / "pypsa_inputs" / str(year) / "flows_observed.csv", index_col=0)
    h.index, o.index = pd.to_datetime(h.index, utc=True), pd.to_datetime(o.index, utc=True)
    idx = h.index[no_slack(h)]
    rows = {}
    for b in BE_BORDERS:
        a, c = b.split("-", 1)
        rows[c] = {"ours": h.loc[idx, f"flow_{b}"].sum() / 1e6,
                   "observed": (o.loc[idx, f"{a}->{c}"] - o.loc[idx, f"{c}->{a}"]).sum() / 1e6}
    t = pd.DataFrame(rows).T
    t.loc["BE total"] = t.sum()
    return t


def fig_be_flows_vs_oet(out):
    oet = pd.read_csv(ROOT / "results" / "phase3" / "oet_backcast_be_flows.csv")
    oet["key"] = oet["border"].str.replace("BE-", "", regex=False)
    order = ["FR", "NL", "DE_LU", "GB", "BE total"]
    series = [  # column, label, colour, hatch
        ("observed", "observed (physical flows)", INK, None),
        ("ours", "our 5-zone model (soft cap)", SERIES[1], None),
        ("scheduled", "ENTSO-E scheduled exchanges", "white", "////"),
        ("oet", "OET PyPSA-Eur backcast", MUTED, None),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    w = 0.2
    for ax, year in zip(axes, (2022, 2023)):
        t = our_be_net(year)
        o = oet[oet.year == year].set_index("key")
        t["scheduled"], t["oet"] = o["net_export_scheduled_twh"], o["net_export_model_twh"]
        t = t.loc[order]
        for k, (col, label, colour, hatch) in enumerate(series):
            xs = [i + (k - 1.5) * w for i in range(len(order))]
            ax.bar(xs, t[col], width=w * 0.92, color=colour, hatch=hatch,
                   edgecolor=MUTED if hatch else colour, lw=0.6 if hatch else 0, label=label)
        # wrong annual direction vs the matching reference: ours vs observed, OET vs scheduled
        for i, key in enumerate(order):
            for col, ref, k in (("ours", "observed", 1), ("oet", "scheduled", 3)):
                if np.sign(t.loc[key, col]) != np.sign(t.loc[key, ref]):
                    v = t.loc[key, col]
                    ax.text(i + (k - 1.5) * w, v + (0.6 if v >= 0 else -0.6), "wrong", ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=6.5, color=CRIT, fontweight="bold", rotation=90)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(3.5, color=GRID, lw=1)
        ax.set_xticks(range(len(order)), ["BE–FR", "BE–NL", "BE–DE-LU", "BE–GB", "BE total"], fontsize=8)
        ax.set_title(str(year), loc="left", fontsize=10, color=INK)
        tidy(ax)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Belgian net export (TWh)\n(< 0 = Belgium imports)", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left", ncol=2, bbox_to_anchor=(0, 1.08))
    fig.text(0.99, 0.01, "wrong = model's annual net in the wrong direction (ours vs physical flows, OET vs scheduled exchanges)",
             ha="right", fontsize=7, color=MUTED)
    fig.tight_layout()
    save(fig, out, "deck_be_flows_vs_oet.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "deck_figures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    fig_response_shares(out)
    fig_shortage_hours(out)
    fig_compute_limit(out)
    fig_timeline(out)
    fig_be_flows_vs_oet(out)


if __name__ == "__main__":
    main()

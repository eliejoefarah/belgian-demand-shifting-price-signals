"""Charts for the review deck of 1 Dec 2026 (presentations/2026-12-01_review_before_phase5): everything done in
Phases 0-4 plus the closing work A1-A7, before Phase 5 starts.

    python -m visualization_scripts.deck_2026_12_01_figures [--out results/deck_figures_1201]

Every number is read from a result file:

  r_item5_rescore.png        results/phase3/item5_rescore.csv (A2 + A3; k=4 captured % on the scoring MEF)
  r_item5_refs.png           same file, the two passing signals + DA price on the three references
  r_two_signals.png          scoring MEF backcast vs the two passing day-ahead signals, 4 days of March 2023
                             (pypsa_model.load_mef, phase3_item5_ensemble.ensemble(anchored=True),
                             results/phase3/price_implied_mef_2023_hourly.csv)
  r_lambda_tradeoff.png      results/phase5/quick_baselines.csv (H-A on the scoring MEF: CO2 vs cost capture)
  r_fleet_scale.png          results/phase3/fleet_scale_response_summary.csv (A5)
  r_herding.png              results/phase5/quick_fleet_summary.csv (H-C on the anchored re-solve)
  r_be_import_max.png        results/phase3/be_import_limit_by_year.csv (Julian point 1)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from visualization_scripts.style import GRID, INK, MUTED, SERIES, apply_style, plt, tidy

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results" / "phase3"
P5 = ROOT / "results" / "phase5"
Y22, Y23 = SERIES[0], SERIES[1]          # year colours fixed across charts (blue 2022, orange 2023)
GOOD = "#0CA30C"

# rescore signal names -> slide labels, top to bottom
RESCORE = [
    ("persistence 7 d", "persistence 7 d (naive)"),
    ("persistence 2 d", "persistence 2 d (naive)"),
    ("option (a) via model", "option (a) via model"),
    ("coupling-aware day-ahead", "coupling-aware"),
    ("PyPSA day-ahead (Δ10)", "PyPSA day-ahead, point"),
    ("PyPSA day-ahead (Δ500)", "PyPSA day-ahead, Δ 500 MW"),
    ("PyPSA day-ahead anchored (Δ10)", "PyPSA day-ahead anchored, point"),
    ("price-implied nearest", "price-implied, nearest tranche"),
    ("ensemble mean (20)", "ensemble mean (unanchored)"),
    ("DA price", "DA price"),
    ("price + 85 €/t × ensemble", "price + 85 €/t × ensemble"),
    ("price + 500 €/t × ensemble", "price + 500 €/t × ensemble"),
    ("Chronos-2 gas share", "Chronos-2 gas share"),
    ("AEF (perfect info)", "average factor (perfect info)"),
    ("price-implied soft (σ 10)", "price-implied MEF (soft)"),
    ("ensemble mean anchored (20)", "anchored ensemble mean"),
]
PASSING = {"price-implied soft (σ 10)", "ensemble mean anchored (20)"}


def save(fig, out, name):
    fig.savefig(out / name, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / name}")


def fig_rescore(out):
    df = pd.read_csv(P3 / "item5_rescore.csv")
    d = df[df.ref == "cong"]
    k4 = d.pivot_table(index="signal", columns="year", values="k4")
    thr = d.groupby("year")["best_persistence_k4"].first() + 20
    names = [n for n, _ in RESCORE if n in k4.index]
    labels = dict(RESCORE)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for yr, col, dy, mk in ((2022, Y22, 0.15, "o"), (2023, Y23, -0.15, "s")):
        ax.axvline(thr[yr], color=col, lw=1.1, ls="--", zorder=1)
        right = yr == 2023
        ax.text(thr[yr] + (0.6 if right else -0.6), len(names) - 2.7, f"pass {yr}\n(naive + 20)", color=col,
                fontsize=7, va="top", ha="left" if right else "right")
        ax.scatter(k4.loc[names, yr], y + dy, s=26, color=col, marker=mk, zorder=3, label=str(yr),
                   edgecolor="white", linewidth=0.6)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, [labels[n] for n in names], fontsize=7.5)
    for t, n in zip(ax.get_yticklabels(), names):
        if n in PASSING:
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.axhspan(len(names) - 2.5, len(names) - 0.5, color=GOOD, alpha=0.08, lw=0)
    ax.set_xlabel("captured % of the perfect-foresight reduction (4 cleanest hours per day, scoring MEF)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    save(fig, out, "r_item5_rescore.png")


def fig_refs(out):
    df = pd.read_csv(P3 / "item5_rescore.csv")
    sig = [("ensemble mean anchored (20)", "anchored ensemble mean"), ("price-implied soft (σ 10)", "price-implied MEF (soft)"),
           ("DA price", "DA price")]
    refs = [("cong", "scoring\nMEF"), ("soft", "soft cap,\nfree flows"), ("be_nom", "all BE\nanchored")]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7), sharey=True)
    for ax, (s, lab) in zip(axes, sig):
        x = np.arange(len(refs))
        for yr, col, dx in ((2022, Y22, -0.18), (2023, Y23, 0.18)):
            v = [df[(df.year == yr) & (df.ref == r) & (df.signal == s)]["k4"].iloc[0] for r, _ in refs]
            ax.bar(x + dx, v, width=0.34, color=col, label=str(yr))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, [r for _, r in refs], fontsize=7)
        ax.set_title(lab, loc="left", fontsize=8.5)
        tidy(ax)
    axes[0].set_ylabel("k=4 captured %")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "r_item5_refs.png")


def fig_two_signals(out, start="2023-03-06", days=4):
    from experiments.phase3_item5_ensemble import ensemble
    from price_signals import pypsa_model as pm
    back = pm.load_mef(2023)
    ens = ensemble(2023, 20, anchored=True)["mean"]
    pi = pd.read_csv(P3 / "price_implied_mef_2023_hourly.csv", index_col=0)
    pi.index = pd.to_datetime(pi.index, utc=True)
    t0 = pd.Timestamp(start, tz="Europe/Brussels").tz_convert("UTC")
    sl = slice(t0, t0 + pd.Timedelta(days=days) - pd.Timedelta(hours=1))
    x = back.loc[sl].index.tz_convert("Europe/Brussels")
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ax.step(x, back.loc[sl], where="post", color=INK, lw=1.6, label="scoring MEF (backcast, the target)")
    ax.step(x, ens.reindex(back.loc[sl].index), where="post", color=SERIES[0], lw=1.5,
            label="anchored ensemble mean (day-ahead)")
    ax.step(x, pi["price_soft"].reindex(back.loc[sl].index), where="post", color=SERIES[1], lw=1.5, ls="--",
            label="price-implied MEF (day-ahead)")
    ax.set_ylabel("marginal CO$_2$ (g/kWh)")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator(tz="Europe/Brussels"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz="Europe/Brussels"))
    tidy(ax)
    save(fig, out, "r_two_signals.png")


def fig_lambda(out):
    q = pd.read_csv(P5 / "quick_baselines.csv")
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    lams = [0, 25, 50, 85, 100, 200, 500, 1000]
    for yr, col, mk in ((2022, Y22, "o"), (2023, Y23, "s")):
        d = q[q.year == yr].set_index("signal")
        pts = [d.loc["DA price"]] + [d.loc[f"price + {l} EUR/t x ensemble MEF"] for l in lams[1:]]
        cx = [p["cost_k4"] for p in pts]
        cy = [p["co2_k4"] for p in pts]
        ax.plot(cx, cy, color=col, lw=1.6, marker=mk, ms=4.5, label=f"{yr}: price + λ × ensemble MEF")
        for l, a, b in zip(lams, cx, cy):
            if l in (0, 85, 500, 1000):
                ax.annotate(f"λ {l}", (a, b), textcoords="offset points", xytext=(4, 5 if yr == 2023 else -10),
                            fontsize=6.8, color=MUTED)
        e = d.loc["ensemble mean MEF (DA)"]
        ax.scatter([e["cost_k4"]], [e["co2_k4"]], color=col, marker="x", s=30, zorder=3)
    ax.scatter([], [], color=MUTED, marker="x", s=30, label="ensemble MEF alone")
    ax.set_xlabel("cost: % of the price-only bill saving kept")
    ax.set_ylabel("CO$_2$: k=4 captured % (scoring MEF)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    save(fig, out, "r_lambda_tradeoff.png")


def fig_fleet_scale(out):
    s = pd.read_csv(P3 / "fleet_scale_response_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    x = np.arange(3)
    labs = ["100k", "500k", "1M"]
    for ax, col_name, title, ref in ((axes[0], "ratio_resolve_over_linear", "Re-solve ÷ linear MEF × load (year ΔCO$_2$)", 1.0),
                                    (axes[1], "slack_pct", "Slack hours (% of the year)", 1.0)):
        for yr, col, dx in ((2022, Y22, -0.18), (2023, Y23, 0.18)):
            v = s[s.year == yr].sort_values("dwellings")[col_name].to_numpy()
            base = ref if col_name.startswith("ratio") else 0
            ax.bar(x + dx, v - base, bottom=base, width=0.34, color=col, label=str(yr))
            for xi, vi in zip(x + dx, v):
                ax.text(xi, vi + (0.002 if col_name.startswith("ratio") else 0.06),
                        f"{vi:.3f}" if col_name.startswith("ratio") else f"{vi:.1f}",
                        ha="center", va="bottom", fontsize=6.8, color=INK)
        ax.axhline(ref, color=MUTED, lw=0.9, ls="--")
        ax.set_xticks(x, labs)
        ax.set_xlabel("dwellings")
        ax.set_title(title, loc="left", fontsize=8.5)
        tidy(ax)
    axes[0].set_ylim(0.99, 1.065)
    axes[1].text(-0.45, 1.05, "limit set before the run: 1 %", fontsize=6.8, color=MUTED, ha="left", va="bottom")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, out, "r_fleet_scale.png")


def fig_herding(out):
    h = pd.read_csv(P5 / "quick_fleet_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    x = np.arange(3)
    ks = [4, 8, 12]
    for n, col, dx, lab in ((500000, SERIES[0], -0.18, "500k"), (1000000, SERIES[2], 0.18, "1M")):
        d = h[h.dwellings == n].set_index("k").loc[ks]
        axes[0].bar(x + dx, d.realized_over_predicted, width=0.34, color=col, label=lab)
        axes[1].bar(x + dx, -d.realized_dco2_t / 1000, width=0.34, color=col, label=lab)
        for xi, r, kt in zip(x + dx, d.realized_over_predicted, -d.realized_dco2_t / 1000):
            axes[0].text(xi, r + 0.01, f"{r:.2f}", ha="center", fontsize=6.8)
            axes[1].text(xi, kt + 2, f"{kt:.0f}", ha="center", fontsize=6.8)
    axes[0].axhline(1, color=MUTED, lw=0.9, ls="--")
    axes[0].set_title("Realised ÷ predicted saving", loc="left", fontsize=8.5)
    axes[1].set_title("Realised saving (kt CO$_2$, 4 months × 2 years)", loc="left", fontsize=8.5)
    for ax in axes:
        ax.set_xticks(x, ["herd: 4 h", "spread: 8 h", "spread: 12 h"])
        tidy(ax)
    axes[0].set_ylim(0, 1.25)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2, title="dwellings", title_fontsize=7)
    fig.tight_layout()
    save(fig, out, "r_herding.png")


def fig_be_imports(out):
    b = pd.read_csv(P3 / "be_import_limit_by_year.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
    ax = axes[0]
    ax.bar(b.year, b.max_h_mw / 1000, color=SERIES[0], width=0.7, label="hourly max")
    ax.plot(b.year, b.p99_h_mw / 1000, color=SERIES[1], marker="o", ms=3.5, lw=1.4, label="p99")
    ax.axhline(6.5, color=MUTED, lw=0.9, ls="--")
    ax.text(2014.6, 6.6, "Elia allocation limit 6.5 GW (from end 2020)", fontsize=6.8, color=MUTED, va="bottom")
    ax.set_ylim(0, 7.6)
    ax.set_title("BE net import (GW)", loc="left", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1, 0.88))
    tidy(ax)
    ax = axes[1]
    ax.bar(b.year, b.net_import_twh, color=[SERIES[1] if v > 0 else SERIES[0] for v in b.net_import_twh], width=0.7)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_title("Net import per year (TWh; < 0 = net export)", loc="left", fontsize=8.5)
    tidy(ax)
    for a in axes:
        a.set_xticks(b.year[::2])
    fig.tight_layout()
    save(fig, out, "r_be_import_max.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "deck_figures_1201"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    for f in (fig_rescore, fig_refs, fig_two_signals, fig_lambda, fig_fleet_scale, fig_herding, fig_be_imports):
        f(out)


if __name__ == "__main__":
    main()

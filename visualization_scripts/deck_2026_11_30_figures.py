"""Charts for the progress deck of 30 Nov 2026 (presentations/2026-11-30_julian_update): work since 19 Nov.

    python -m visualization_scripts.deck_2026_11_30_figures [--out results/deck_figures_1130]

Every number is read from a result file (paths in each function); the one exception (exploratory DA-price score,
not saved to a CSV) is a constant with its log reference.

  d30_highs_vs_gurobi.png       results/fleet/highs_test20_2023/compare_vs_gurobi.csv (temp_phase5_log.md 1.8)
  d30_import_diagnostics.png    results/phase3/imports_diagnostics.csv (temp_phase3_log.md, item 6)
  d30_price_coupling.png        results/phase3/price_coupling.csv (item 6, price-coupling check)
  d30_response_shares.png       results/phase3/item5_response_check.csv (item 5, step 1)
  d30_price_consistency.png     results/phase3/coupling_aware_mef_price.csv (coupling-aware MEF, test 1)
  d30_signal_capture.png        item5_forecast_eval / item5_signal_vs_pypsa / coupling_aware_mef_signal /
                                item5_delta_eval / item5_ensemble_eval CSVs (all item 5 day-ahead tests)
  d30_knife_edge_week.png       PyPSA backcast vs day-ahead (fc) vs ensemble mean, one week of 2023
  d30_horizon_value.png         results/phase4/item8_horizon_value_grid_mpc_window.csv + calibrations,
                                water-heater summary (item 8, Step 0)
  d30_timeline.png              PLAN.md timeline, status 30 Nov
  d30_kpi_test.png              tests/test_discomfort_kpi_offset.py run() rows (item 2, fake-house KPI test)
  d30_kpi_test_output.txt       the same test's printed table (read by diagrams/diag_08_kpi_test_code.tex)
  d30_kpi_fix_output.txt        tests/test_discomfort_kpi_fix.py printed table (read by diagrams/diag_09_kpi_fix.tex)
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from visualization_scripts.style import GRID, INK, MUTED, SERIES, apply_style, plt, tidy

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results" / "phase3"
GOOD, CRIT = "#0CA30C", "#D03B3B"
Y22, Y23 = SERIES[0], SERIES[1]          # year colours (blue 2022, orange 2023), fixed across charts
BASE = "d10_floor_cost-main_pmax-cap7d_soft_link-0.99"
# Exploratory (not pre-registered, not saved to CSV): observed DA price as signal scored on the PyPSA MEF,
# k=4 captured %; temp_phase3_log.md, "Coupling-aware MEF results", bullet "Exploratory".
DA_PRICE_K4 = {2022: -19.9, 2023: 25.0}


def save(fig, out, name):
    fig.savefig(out / name, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / name}")


def legend_years(ax, **kw):
    ax.legend(frameon=False, fontsize=8, **kw)


def fig_highs(out):
    c = pd.read_csv(ROOT / "results/fleet/highs_test20_2023/compare_vs_gurobi.csv", index_col=0)
    c = c.sort_values("wall_ratio")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    y = np.arange(len(c))
    ax = axes[0]
    ax.axvspan(-0.1, 0.1, color=GRID, alpha=0.7, lw=0)
    ax.scatter(c["opex_rel_diff_%"], y, s=22, color=SERIES[0], zorder=3)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, [f"house {h}" for h in c.index], fontsize=7)
    ax.set_xlabel("opex, HiGHS − Gurobi (%)")
    ax.set_title("Same results: total +0.009 %", loc="left", fontsize=9)
    tidy(ax)
    ax = axes[1]
    ax.barh(y, c["wall_ratio"], height=0.6, color=SERIES[0])
    ax.axvline(1, color=MUTED, lw=0.8)
    for yi, (r, m) in enumerate(zip(c["wall_ratio"], c["wall_min_highs"])):
        if r > 6:
            ax.text(r + 0.2, yi, f"{m / 60:.1f} h", va="center", fontsize=7, color=INK)
    ax.set_xlabel("wall time, HiGHS / Gurobi (×)")
    ax.set_title(f"Slower: ×{c.wall_min_highs.sum() / c.wall_min_gurobi.sum():.1f} in total", loc="left", fontsize=9)
    tidy(ax)
    fig.tight_layout()
    save(fig, out, "d30_highs_vs_gurobi.png")


IMPORT_LABELS = [  # variant, label, baseline
    ("fr_nuclear_observed", "FR nuclear at observed output", "cap7d_soft"),
    ("link_p95", "link limits p95", "cap7d_soft"),
    ("link_max", "link limits = observed max", "cap7d_soft"),
    ("fix_other_borders", "non-BE borders at observed flows", "cap7d_soft"),
    ("nl_other_gas", "NL 'Other' counted as gas", "main"),
    ("gb_decoupled", "GB decoupled (explicit auctions)", "cap7d_soft"),
    ("np_box_be", "BE net position in JAO min/max box", "cap7d_soft"),
    ("maxbex", "hourly JAO MaxBex border limits", "cap7d_soft"),
    ("be_ttf", "BE gas priced at TTF (not ZTP)", "cap7d_soft"),
    ("fix_be_borders", "BE borders at observed flows\n(check: imposes the answer)", "cap7d_soft"),
]


def fig_import_diagnostics(out):
    d = pd.read_csv(P3 / "imports_diagnostics.csv").set_index(["year", "variant"])
    rows = []
    for v, lab, base in IMPORT_LABELS:
        r = {"label": lab}
        for y in (2022, 2023):
            g0, g = d.loc[(y, base), "import_share_gap_pp"], d.loc[(y, v), "import_share_gap_pp"]
            r[y] = 100 * (g0 - g) / g0
        rows.append(r)
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    y = np.arange(len(t))[::-1]
    h = 0.36
    ax.barh(y + h / 2, t[2022], height=h, color=Y22, label="2022")
    ax.barh(y - h / 2, t[2023], height=h, color=Y23, label="2023")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.axvline(50, color=INK, lw=0.8, ls="--")
    ax.text(51, y[0] + 0.55, "≥ 50 % in both years\n= a cause (pre-registered)", fontsize=7, color=INK, va="bottom")
    ax.set_yticks(y, t["label"], fontsize=8)
    ax.set_xlabel("share of the BE import-share gap removed (%)")
    ax.set_xlim(-30, 110)
    ax.axhspan(-0.6, 0.6, color=GRID, alpha=0.6, lw=0)
    for yi, (a, b) in zip(y, zip(t[2022], t[2023])):
        if abs(a) < 0.05 and abs(b) < 0.05:
            ax.text(1, yi, "0 / 0 (no effect)", va="center", fontsize=7, color=MUTED)
    legend_years(ax, loc="center right")
    tidy(ax)
    save(fig, out, "d30_import_diagnostics.png")


def fig_price_coupling(out):
    d = pd.read_csv(P3 / "price_coupling.csv")
    d = d[(d.variant == "cap7d_soft") & (d.border != "BE-GB")]
    borders = ["BE-FR", "BE-NL", "BE-DE_LU"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, y in zip(axes, (2022, 2023)):
        g = d[d.year == y].set_index("border").loc[borders]
        x = np.arange(len(borders))
        ax.bar(x - 0.19, g["coupled_obs_pct"], width=0.36, color=MUTED, label="observed")
        ax.bar(x + 0.19, g["coupled_model_pct"], width=0.36, color=SERIES[0], label="PyPSA (cap7d_soft)")
        for xi, (o, m) in enumerate(zip(g["coupled_obs_pct"], g["coupled_model_pct"])):
            ax.text(xi - 0.19, o + 1.5, f"{o:.0f}", ha="center", fontsize=7)
            ax.text(xi + 0.19, m + 1.5, f"{m:.0f}", ha="center", fontsize=7)
        ax.set_xticks(x, [b.replace("_LU", "") for b in borders])
        ax.set_title(str(y), loc="left", fontsize=9)
        ax.set_ylim(0, 118)
        tidy(ax)
    axes[0].set_ylabel("hours with equal BE price (%)")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, out, "d30_price_coupling.png")


def fig_response(out):
    d = pd.read_csv(P3 / "item5_response_check.csv").set_index(["year", "variant"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    cats = [("ccgt_hourly_pct", "10 BE CCGTs"), ("net_imports_hourly_pct", "net imports")]
    for ax, y in zip(axes, (2022, 2023)):
        x = np.arange(len(cats))
        series = [("observed", "observed", MUTED), ("cap7d_soft", "PyPSA (cap7d_soft)", SERIES[0]),
                  ("cap7d_soft_anchor_be_nom", "PyPSA anchored on DA nominations", SERIES[6])]
        series = [t for t in series if (y, t[0]) in d.index]
        w = 0.8 / len(series)
        for j, (v, lab, col) in enumerate(series):
            vals = [d.loc[(y, v), c] for c, _ in cats]
            xs = x + (j - (len(series) - 1) / 2) * w
            ax.bar(xs, vals, width=w * 0.92, color=col, label=lab)
            for xi, val in zip(xs, vals):
                ax.text(xi, val + 1, f"{val:.0f}", ha="center", fontsize=7)
        bias = [f"{d.loc[(y, v), 'mef_bias_hourly_pct']:+.1f} %" for v, _, _ in series[1:]]
        ax.set_title(f"{y}: MEF bias indicator " + " / ".join(bias), loc="left", fontsize=8.5)
        ax.set_xticks(x, [l for _, l in cats])
        ax.set_ylim(0, 50)
        tidy(ax)
    axes[0].set_ylabel("share of hourly residual-\nload changes met (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "d30_response_shares.png")


def fig_price_consistency(out):
    """Option (a) vs PyPSA, all hours and price-separated BE hours (coupling-aware dropped from the deck, 30 Nov)."""
    d = pd.read_csv(P3 / "coupling_aware_mef_price.csv")
    d = d[(d.tau == 1) & (d.partial_rule == "pypsa")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    an = pd.read_csv(P3 / "anchor_eval.csv")
    an = an[(an.test == "price_consistency") & (an.model == "anchor_be_nom")].set_index(["year", "subset"])["value"]
    d = d.copy()
    d["mae_anchor"] = [an.get((y, r), np.nan) for y, r in zip(d.year, d.regime)]
    models = [("mae_option_a", "option (a), BE merit order", MUTED), ("mae_pypsa", "PyPSA, 5 zones", SERIES[0]),
              ("mae_anchor", "PyPSA anchored on DA nominations", SERIES[6])]
    regimes = [("all", "all hours"), ("separated", "BE price-separated\nhours")]
    w = 0.8 / len(models)
    for ax, y in zip(axes, (2022, 2023)):
        g = d[d.year == y].set_index("regime")
        for i, (reg, _) in enumerate(regimes):
            for j, (c, lab, col) in enumerate(models):
                v = g.loc[reg, c]
                x = i + (j - (len(models) - 1) / 2) * w
                ax.bar(x, v, width=w * 0.92, color=col, label=lab if i == 0 else None)
                ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=8)
        ax.set_title(str(y), loc="left", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(regimes)), [r[1] for r in regimes], fontsize=7.5)
        tidy(ax)
    axes[0].set_ylabel("|implied marginal cost − observed\nBE price|, MAE (EUR/MWh)")
    axes[0].set_ylim(0, 75)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    save(fig, out, "d30_price_consistency.png")


def _cap(df, year, **sel):
    g = df[df.year == year]
    for k, v in sel.items():
        g = g[g[k] == v]
    return float(g.iloc[0]["captured_k4_pct"] if "captured_k4_pct" in g else g.iloc[0]["k4"])


def fig_signal_capture(out):
    # 30 Nov deck = the cap7d_soft reference as presented (the default files moved to the scoring MEF the same evening;
    # re-scored table: results/phase3/item5_rescore.csv)
    fe = pd.read_csv(P3 / "item5_forecast_eval_ref-soft.csv")
    sv = pd.read_csv(P3 / "item5_signal_vs_pypsa.csv")
    ca = pd.read_csv(P3 / "coupling_aware_mef_signal.csv")
    de = pd.read_csv(P3 / "item5_delta_eval.csv")
    en = pd.read_csv(P3 / "item5_ensemble_eval_ref-soft.csv")
    rows = []
    for y in (2022, 2023):
        best = max(_cap(fe, y, variant="persist_2d"), _cap(fe, y, variant="persist_7d"))
        r = {"year": y, "naive: MEF of 2 or 7 days earlier": best,
             "PyPSA day-ahead (point forecast)": _cap(fe, y, variant="fc"),
             "option (a), day-ahead": _cap(sv, y, signal="a_via", scored_against="pypsa"),
             "coupling-aware, day-ahead": _cap(ca, y, tau=1, partial_rule="pypsa", variant="coupling_aware_fc"),
             "PyPSA at Δ 500 MW (fleet scale)": float(de[(de.year == y) & (de.delta_mw == 500)
                                                          & (de.signal == "pypsa_fc")].iloc[0]["captured_k4_pct"]),
             "day-ahead price (exploratory)": DA_PRICE_K4[y],
             "ensemble mean, 20 scenarios": _cap(en, y, variant="ens20_mean")}
        rows.append(r)
    t = pd.DataFrame(rows).set_index("year")
    sigs = list(t.columns)                       # 30 Nov: pass lines removed, naive baseline shown as a bar
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    y = np.arange(len(sigs))[::-1]
    h = 0.36
    ax.barh(y + h / 2, t.loc[2022, sigs], height=h, color=Y22, label="2022")
    ax.barh(y - h / 2, t.loc[2023, sigs], height=h, color=Y23, label="2023")
    for yr, off in ((2022, h / 2), (2023, -h / 2)):
        for yy, c in zip(y, sigs):
            v = t.loc[yr, c]
            ax.text(v + (0.6 if v >= 0 else -0.6), yy + off, f"{v:.0f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=6.5, color=INK)
    ax.axhline(len(sigs) - 1.5, color=GRID, lw=1)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, sigs, fontsize=8)
    ax.set_xlabel("share of the best possible reduction captured, 4 cleanest hours a day (%)")
    ax.set_xlim(-25, 35)
    legend_years(ax, loc="lower right")
    tidy(ax)
    save(fig, out, "d30_signal_capture.png")


def _mef(path):
    h = pd.read_csv(path, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True)
    return h["mef_g_per_kwh"]


def fig_knife_edge(out, start="2023-03-06", days=4):
    pp = P3 / "pypsa"
    back = _mef(pp / f"2023_{BASE}_hourly.csv")
    fc = _mef(pp / f"2023_{BASE}_fc_hourly.csv")
    ens = pd.concat({s: _mef(pp / "ensemble" / f"2023_s{s:02d}_hourly.csv") for s in range(20)}, axis=1).mean(axis=1)
    t0 = pd.Timestamp(start, tz="Europe/Brussels").tz_convert("UTC")
    sl = slice(t0, t0 + pd.Timedelta(days=days) - pd.Timedelta(hours=1))
    x = back.loc[sl].index.tz_convert("Europe/Brussels")
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ax.step(x, back.loc[sl], where="post", color=INK, lw=1.6, label="PyPSA backcast (scoring MEF)")
    ax.step(x, fc.loc[sl], where="post", color=SERIES[0], lw=1.2, ls="--", label="PyPSA day-ahead (point forecast)")
    ax.step(x, ens.loc[sl], where="post", color=SERIES[1], lw=1.6, label="ensemble mean (20 scenarios)")
    ax.set_ylabel("marginal CO$_2$ (g/kWh)")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator(tz="Europe/Brussels"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz="Europe/Brussels"))
    tidy(ax)
    save(fig, out, "d30_knife_edge_week.png")


def fig_horizon(out):
    """Value of looking past the MPC window, scoring MEF, perfect foresight (30 Nov evening, Julian point 4):
    any 4 hours (no device limits, part 1) vs each device's own window (part 3, both years pooled)."""
    g = pd.read_csv(ROOT / "results/phase4/item8_horizon_value_grid_mpc_window.csv")
    c = pd.read_csv(ROOT / "results/phase4/item8_horizon_value_constrained.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    s = g[(g.series == "pypsa_mef") & (g.k == 4)].sort_values("lead_h")
    ax.plot(s.lead_h, s.extra_vs_mpc_window_pct, color=SERIES[0], lw=2, marker="o", ms=4,
            label="no device limits (4 cleanest hours)")
    for dev, col, lab in (("total", SERIES[1], "device windows: all devices"),
                          ("water_heater", SERIES[2], "water heaters"), ("ev", SERIES[3], "EVs")):
        d = c[c.device == dev].groupby("lead_h")["reduction_t"].sum()
        ax.plot(d.index, 100 * (d / d.loc[0] - 1), color=col, lw=2 if dev == "total" else 1.2, marker="o",
                ms=4 if dev == "total" else 3, label=lab)
    tot = c[c.device == "total"].groupby("lead_h")["reduction_t"].sum()
    ax.annotate(f"device windows: +{100 * (tot.max() / tot.loc[0] - 1):.0f} %, flat from ~48 h", xy=(96, 4),
                xytext=(70, 30), fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("hours added after the MPC window")
    ax.set_ylabel("extra reduction vs the MPC's\nown window, perfect foresight (%)")
    ax.set_xticks([0, 24, 48, 72, 96, 120, 144])
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    save(fig, out, "d30_horizon_value.png")


TIMELINE = [  # label, start, end, colour  (PLAN.md timeline; status 30 Nov)
    ("Phases 0–4 + Julian's 19 Nov items", "2026-11-02", "2026-11-26", GOOD),
    ("Phase 5: signal builder (plan: 7 Nov–11 Dec)", "2026-12-01", "2026-12-11", SERIES[0]),
    ("Phase 6: fleet results + scale-up", "2026-12-12", "2026-12-23", SERIES[0]),
    ("Phase 7: grid foresight", "2027-01-04", "2027-01-15", SERIES[0]),
    ("Writing and revisions", "2027-01-04", "2027-04-30", MUTED),
]


def fig_timeline(out, today="2026-11-30", submission="2027-05-15"):
    fig, ax = plt.subplots(figsize=(7.6, 2.4))
    for i, (lab, a, b, col) in enumerate(TIMELINE[::-1]):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ax.barh(i, (b - a).days + 1, left=a, height=0.5, color=col)
        ax.text(a - pd.Timedelta(days=2), i, lab, ha="right", va="center", fontsize=7.5,
                bbox=dict(fc="#fcfcfb", ec="none", pad=1.0))
    for d, lab in ((today, "today"), (submission, "submission")):
        ax.axvline(pd.Timestamp(d), color=CRIT, lw=1)
        ax.text(pd.Timestamp(d), len(TIMELINE) - 0.3, lab, color=CRIT, fontsize=7, ha="center")
    ax.set_yticks([])
    ax.set_xlim(pd.Timestamp("2026-08-15"), pd.Timestamp("2027-05-31"))
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    tidy(ax)
    ax.spines["left"].set_visible(False)
    save(fig, out, "d30_timeline.png")


def _kpi_test(name="test_discomfort_kpi_offset"):
    """A test module of tests/, loaded from its path (tests/ is not a package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fig_kpi_test(out):
    """The fake-house KPI test: its rows drawn as a timeline, and its printed output saved for the deck."""
    import contextlib
    import io
    m = _kpi_test()
    rows = m.run()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m.show(rows)
    (out / "d30_kpi_test_output.txt").write_text(buf.getvalue().strip("\n") + "\n")
    print(f"saved {out / 'd30_kpi_test_output.txt'}")

    t0 = rows[0][0]
    h = lambda t: (t - t0).total_seconds() / 3600  # hours from the first step
    step_h = m.STEP.total_seconds() / 3600
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    lo, hi = m.OCCUPIED[0] - 1.5, m.OCCUPIED[0] + 0.6
    for t, T0, T1, band, band_kpi, k, e in rows:
        a, b = h(t), h(t) + step_h
        if band[0] >= lo:  # occupied band: shade it; the absent band [5, 40] covers the whole axis
            ax.fill_between([a, b], band[0], band[1], color=GOOD, alpha=0.12, lw=0)
        ax.plot([a, b], [band[0]] * 2, color=GOOD, lw=2.2, solid_capstyle="butt")
        ax.plot([a, b], [band_kpi[0]] * 2, color=CRIT, lw=1.6, ls=(0, (4, 2)))
        if T1 < band_kpi[0]:
            ax.fill_between([a, b], [band_kpi[0]] * 2, [T0, T1], color=CRIT, alpha=0.25, lw=0)
            ax.text(b - 0.03 * step_h, band_kpi[0] + 0.08, f"KPI uses the bound of step {t - m.STEP:%H:%M}, {band_kpi[0]:.1f} °C\n"
                    f"→ books {k:.3f} Kh (red area)", color=CRIT,
                    fontsize=7.5, fontweight="bold", ha="right", va="bottom")
        if band[0] < lo:  # band of step t is far below the axis: say where it is
            ax.annotate(f"eq. (7.21): bound of step {t:%H:%M} = {band[0]:.0f} °C\n(band [{band[0]:.0f}, "
                        f"{band[1]:.0f}] °C, nobody home) → {e:.0f} Kh", xy=(a + 0.12 * step_h, lo),
                        xytext=(a + 0.03 * step_h, lo + 0.42), color=GOOD, fontsize=7.5, fontweight="bold",
                        arrowprops=dict(arrowstyle="-|>", color=GOOD, lw=1.2))
        else:
            ax.text((a + b) / 2, band[0] + 0.12, f"people home: band [{band[0]:.1f}, {band[1]:.1f}] °C\n"
                    f"KPI {k:.0f} Kh, eq. (7.21) {e:.0f} Kh", ha="center", fontsize=7.5, color=INK)
    T = [(h(r[0]), r[1]) for r in rows] + [(h(rows[-1][0]) + step_h, rows[-1][2])]
    ax.plot(*zip(*T), color=INK, lw=2, marker="o", ms=4, zorder=5)
    leave = h(m.LEAVE)
    ax.axvline(leave, color=MUTED, lw=0.8, ls=":")
    ax.text(leave, hi + 0.03, "08:00 people leave, heating stops", ha="center", va="bottom", fontsize=7.5,
            color=MUTED)
    ticks = [h(r[0]) for r in rows] + [T[-1][0]]
    ax.set_xticks(ticks, [f"{(t0 + pd.Timedelta(hours=x)):%H:%M}" for x in ticks])
    ax.set_xlim(ticks[0] - 0.02, ticks[-1] + 0.02)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("°C")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Line2D([], [], color=INK, lw=2, marker="o", ms=4, label="indoor temperature"),
                       Line2D([], [], color=GOOD, lw=2.2, label="lower bound of step t: eq. (7.21)"),
                       Line2D([], [], color=CRIT, lw=1.6, ls=(0, (4, 2)),
                              label="lower bound the KPI uses: step t − Δt"),
                       Patch(color=CRIT, alpha=0.25, label="discomfort the KPI books")],
              loc="lower left", frameon=False, fontsize=7.5)
    tidy(ax)
    fig.tight_layout()
    save(fig, out, "d30_kpi_test.png")


def fig_kpi_fix(out):
    """tests/test_discomfort_kpi_fix.py: its printed table (as coded / fix / t + Δt vs eq. 7.21), saved for the deck."""
    import contextlib
    import io
    m = _kpi_test("test_discomfort_kpi_fix")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m.show(*m.run())
    (out / "d30_kpi_fix_output.txt").write_text(buf.getvalue().strip("\n") + "\n")
    print(f"saved {out / 'd30_kpi_fix_output.txt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "deck_figures_1130"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    for f in (fig_highs, fig_import_diagnostics, fig_price_coupling, fig_response, fig_price_consistency,
              fig_signal_capture, fig_knife_edge, fig_horizon, fig_timeline, fig_kpi_test,
              fig_kpi_fix):
        f(out)


if __name__ == "__main__":
    main()

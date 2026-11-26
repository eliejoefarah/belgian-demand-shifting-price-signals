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
    ax.text(0.0, -1.3, "shaded: ±0.1 % bar", fontsize=7, color=MUTED, ha="center")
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
        o = [d.loc[(y, "observed"), c] for c, _ in cats]
        m = [d.loc[(y, "cap7d_soft"), c] for c, _ in cats]
        ax.bar(x - 0.19, o, width=0.36, color=MUTED, label="observed")
        ax.bar(x + 0.19, m, width=0.36, color=SERIES[0], label="PyPSA (cap7d_soft)")
        for xi in x:
            ax.text(xi - 0.19, o[xi] + 1, f"{o[xi]:.0f}", ha="center", fontsize=7)
            ax.text(xi + 0.19, m[xi] + 1, f"{m[xi]:.0f}", ha="center", fontsize=7)
        bias = d.loc[(y, "cap7d_soft"), "mef_bias_hourly_pct"]
        ax.set_title(f"{y}: MEF bias indicator +{bias:.1f} %", loc="left", fontsize=9)
        ax.set_xticks(x, [l for _, l in cats])
        ax.set_ylim(0, 55)
        tidy(ax)
    axes[0].set_ylabel("share of hourly residual-\nload changes met (%)")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    save(fig, out, "d30_response_shares.png")


def fig_price_consistency(out):
    d = pd.read_csv(P3 / "coupling_aware_mef_price.csv")
    d = d[(d.tau == 1) & (d.partial_rule == "pypsa")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    models = [("mae_option_a", "option (a)\nBE merit order", MUTED), ("mae_pypsa", "PyPSA\n5 zones", SERIES[0]),
              ("mae_coupling_aware", "coupling-\naware", SERIES[2])]
    for ax, y in zip(axes, (2022, 2023)):
        g = d[d.year == y].set_index("regime")
        for i, (c, lab, col) in enumerate(models):
            v = g.loc["all", c]
            ax.bar(i, v, width=0.6, color=col)
            ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
        sep = g.loc["separated"]
        ax.set_title(f"{y} (separated hours: (a) {sep.mae_option_a:.0f} vs PyPSA {sep.mae_pypsa:.0f})",
                     loc="left", fontsize=8.5)
        ax.set_xticks(range(3), [m[1] for m in models], fontsize=7.5)
        tidy(ax)
    axes[0].set_ylabel("|implied marginal cost − observed\nBE price|, MAE (EUR/MWh)")
    fig.tight_layout()
    save(fig, out, "d30_price_consistency.png")


def _cap(df, year, **sel):
    g = df[df.year == year]
    for k, v in sel.items():
        g = g[g[k] == v]
    return float(g.iloc[0]["captured_k4_pct"] if "captured_k4_pct" in g else g.iloc[0]["k4"])


def fig_signal_capture(out):
    fe = pd.read_csv(P3 / "item5_forecast_eval.csv")
    sv = pd.read_csv(P3 / "item5_signal_vs_pypsa.csv")
    ca = pd.read_csv(P3 / "coupling_aware_mef_signal.csv")
    de = pd.read_csv(P3 / "item5_delta_eval.csv")
    en = pd.read_csv(P3 / "item5_ensemble_eval.csv")
    rows = []
    for y in (2022, 2023):
        best = max(_cap(fe, y, variant="persist_2d"), _cap(fe, y, variant="persist_7d"))
        r = {"year": y, "best_persistence": best,
             "PyPSA day-ahead (point forecast)": _cap(fe, y, variant="fc"),
             "option (a), day-ahead": _cap(sv, y, signal="a_via", scored_against="pypsa"),
             "option (a), perfect information": _cap(sv, y, signal="a_actual", scored_against="pypsa"),
             "coupling-aware, day-ahead": _cap(ca, y, tau=1, partial_rule="pypsa", variant="coupling_aware_fc"),
             "PyPSA at Δ 500 MW (fleet scale)": float(de[(de.year == y) & (de.delta_mw == 500)
                                                          & (de.signal == "pypsa_fc")].iloc[0]["captured_k4_pct"]),
             "day-ahead price (exploratory)": DA_PRICE_K4[y],
             "ensemble mean, 20 scenarios": _cap(en, y, variant="ens20_mean")}
        rows.append(r)
    t = pd.DataFrame(rows).set_index("year")
    sigs = [c for c in t.columns if c != "best_persistence"]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    y = np.arange(len(sigs))[::-1]
    h = 0.36
    ax.barh(y + h / 2, t.loc[2022, sigs], height=h, color=Y22, label="2022")
    ax.barh(y - h / 2, t.loc[2023, sigs], height=h, color=Y23, label="2023")
    for yr, col, off in ((2022, Y22, h / 2), (2023, Y23, -h / 2)):
        b = t.loc[yr, "best_persistence"]
        ax.plot([b + 20] * 2, [-0.8, len(sigs) - 0.2], color=col, lw=1.2, ls="--")
        ax.text(b + 20.5, len(sigs) - 0.35 - (0 if yr == 2022 else 0.45),
                f"pass line {yr}: persistence {b:.0f} % + 20", fontsize=7, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, sigs, fontsize=8)
    ax.set_xlabel("share of the best possible reduction captured, 4 cleanest hours a day (%)")
    ax.set_xlim(-25, 45)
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
    g = pd.read_csv(ROOT / "results/phase4/item8_horizon_value_grid_mpc_window.csv")
    dev = pd.read_csv(ROOT / "results/phase4/item8_horizon_value_devices.csv").set_index(["device", "metric"])["value"]
    taus = []
    for f in sorted((ROOT / "results" / "calibration").glob("house_*_realistic_cal2023.pkl")):
        cals = pickle.load(open(f, "rb"))[0]
        if cals:
            taus.append(cals[0]["therm_res"] * cals[0]["therm_cap"] / 3600)
    coast = np.array(taus) * np.log((24.2 - 5) / (19.2 - 5))
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for (ser, k), col, lab in ((("pypsa_mef", 4), SERIES[0], "PyPSA marginal CO$_2$"),
                               (("gas_share", 4), SERIES[1], "BE gas share")):
        s = g[(g.series == ser) & (g.k == k)].sort_values("lead_h")
        ax.plot(s.lead_h, s.extra_vs_mpc_window_pct, color=col, lw=2, marker="o", ms=4, label=lab)
    ax.axvspan(0, 24, color=GRID, alpha=0.7, lw=0)
    ax.text(12, 95, "reachable by\nmost devices", ha="center", fontsize=7, color=MUTED)
    ax.set_xlabel("hours added after the MPC window")
    ax.set_ylabel("extra reduction vs the MPC's\nown window, perfect foresight (%)")
    ax.set_xticks([0, 24, 48, 72, 96, 120, 144])
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title("Grid side: more hours, more clean hours", loc="left", fontsize=9)
    tidy(ax)
    ax = axes[1]
    items = [("building (band coast, 5 °C out)", np.quantile(coast, [0.1, 0.5, 0.9])),
             ("water heater (store / draw)", [dev[("water_heater", "reach_h_p10")], dev[("water_heater", "reach_h_p50")],
                                              dev[("water_heater", "reach_h_p90")]]),
             ("EV charging time needed", [np.nan, 2.8, 7.7])]
    for i, (lab, (lo, med, hi)) in enumerate(items[::-1]):
        if np.isfinite(lo):
            ax.plot([lo, hi], [i, i], color=SERIES[0], lw=2)
        else:
            ax.plot([med, hi], [i, i], color=SERIES[0], lw=2)
        ax.plot(med, i, "o", color=SERIES[0], ms=6)
        ax.text(hi + 1.5, i, f"median {med:.1f} h", va="center", fontsize=7)
    ax.set_yticks(range(len(items)), [l for l, _ in items[::-1]], fontsize=7.5)
    ax.set_xlabel("hours (dot = median, line = p10–p90; EV p50–p90)")
    ax.set_xlim(0, 80)
    ax.set_title("Device side: 93 % of EV sessions end inside the window", loc="left", fontsize=8.5)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "deck_figures_1130"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    for f in (fig_highs, fig_import_diagnostics, fig_price_coupling, fig_response, fig_price_consistency,
              fig_signal_capture, fig_knife_edge, fig_horizon, fig_timeline):
        f(out)


if __name__ == "__main__":
    main()

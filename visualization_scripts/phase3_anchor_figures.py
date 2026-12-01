"""Evaluation of the anchored PyPSA variants vs the soft-cap model, one figure per criterion (30 Nov).

    python -m visualization_scripts.phase3_anchor_figures

Models: PyPSA soft cap (cap7d_soft, the old scoring MEF), anchored on congested borders only (be_nom_cong, the new
scoring MEF), anchored on all BE borders (be_nom, diagnostic: asymmetric). Design and decisions: temp_phase3_log.md,
"Anchored-BE-flows PyPSA variant" and "Follow-up 1". Inputs: results/phase3/emissions_vs_observed_{cancellation,
duration}.csv, item5_response_check.csv, results/phase3/pypsa/*_hourly.csv, Elia physical flows (data/), observed
prices (experiments.phase3_coupling_aware_mef.load_year). Writes results/phase3/anchor_figures/*.png:
  1_co2_error_levels   CO2 error at four aggregation levels, 5 zones and BE, both years
  2_co2_error_by_zone  CO2 error per zone, each fuel each hour
  3_symmetry           MEF of +10 MW vs -10 MW, hour by hour (2023; 2022 for the new MEF)
  4_be_gas_duration    BE gas duration curves vs observed
  5_flow_agreement     hourly correlation of the BE border flows with the physical flows
  6_response_shares    who absorbs hourly BE residual-load changes; share of the extra MWh met by BE units
  7_price_and_mef      price consistency (information only) and mean MEF
"""
from pathlib import Path

import numpy as np
import pandas as pd

from visualization_scripts.style import GRID, INK, MUTED, SERIES, apply_style, plt, tidy

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results" / "phase3"
OUT = P3 / "anchor_figures"
BASE = "d10_floor_cost-main_pmax-cap7d_soft_link-0.99"
# key: (label, colour, run-tag suffix, name in emissions_vs_observed, name in item5_response_check); validated trio
SHORT = {"soft": "PyPSA soft cap\n(old scoring MEF)", "cong": "Anchored, congested borders only\n(new scoring MEF)",
         "nom": "Anchored, all BE borders\n(diagnostic)"}
MODELS = {
    "soft": ("PyPSA soft cap (old scoring MEF)", SERIES[0], "", "pypsa_cap7d_soft", "cap7d_soft"),
    "cong": ("Anchored, congested borders only (new scoring MEF)", SERIES[5], "_anchor-be_nom_cong",
             "pypsa_cap7d_soft_anchor_be_nom_cong", "cap7d_soft_anchor_be_nom_cong"),
    "nom": ("Anchored, all BE borders (diagnostic, asymmetric)", SERIES[6], "_anchor-be_nom",
            "pypsa_cap7d_soft_anchor_be_nom", "cap7d_soft_anchor_be_nom"),
}
OBS = MUTED
YEARS = (2022, 2023)
LEVELS = [("net_year", "all fuels,\nwhole year"), ("fuel_year", "each fuel,\nwhole year"),
          ("fuel_month", "each fuel,\neach month"), ("fuel_hour", "each fuel,\neach hour")]


def _read(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def _hourly(year: int, key: str, delta: str = "d10") -> pd.DataFrame | None:
    f = P3 / "pypsa" / f"{year}_{BASE.replace('d10', delta, 1)}{MODELS[key][2]}_hourly.csv"
    return _read(f) if f.exists() else None


def _bars(ax, groups, values: dict, keys, fmt="{:.0f}", label_keys=None):
    """Grouped bars: values[key] = list per group; 2 px gaps between bars (white edge)."""
    x = np.arange(len(groups))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        col = OBS if k in ("obs", "nomination") else MODELS[k][1]
        xs = x + (j - (len(keys) - 1) / 2) * w
        ax.bar(xs, values[k], width=w, color=col, edgecolor="white", linewidth=1.5, zorder=2)
        if label_keys is None or k in label_keys:
            for xi, v in zip(xs, values[k]):
                if np.isfinite(v):
                    ax.text(xi, v, " " + fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=INK, rotation=90)
    ax.set_xticks(x, groups, fontsize=7.5)
    tidy(ax)
    ax.grid(axis="x", visible=False)


def _legend(fig, keys, obs=False, y=1.0, ncol=None):
    from matplotlib.patches import Patch
    h = ([Patch(color=OBS, label="Observed")] if obs else []) + [Patch(color=MODELS[k][1], label=MODELS[k][0]) for k in keys]
    fig.legend(handles=h, loc="upper center", ncol=ncol or len(h), frameon=False, fontsize=8, bbox_to_anchor=(0.5, y))


def fig_levels():
    c = pd.read_csv(P3 / "emissions_vs_observed_cancellation.csv")
    keys = ["soft", "cong", "nom"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
    for ci, zone in enumerate(("5 zones", "BE")):
        for ri, y in enumerate(YEARS):
            ax = axes[ri, ci]
            vals = {k: [float(c[(c.zone == zone) & (c.year == y) & (c.model == MODELS[k][3]) & (c.level == lv)]
                              ["error_pct_of_obs"].iloc[0]) for lv, _ in LEVELS] for k in keys}
            _bars(ax, [l for _, l in LEVELS], vals, keys, "{:.1f}")
            ax.set_title(f"{'All 5 zones' if zone == '5 zones' else 'Belgium'}, {y}", loc="left", fontweight="bold",
                         fontsize=10)
            ax.set_ylim(0, 75 if zone == "BE" else 32)
            if ci == 0:
                ax.set_ylabel("CO$_2$ error, % of observed")
    _legend(fig, keys, y=1.01)
    fig.suptitle("CO$_2$ error vs observed generation × same rates, four ways of adding it up (lower = better)",
                 x=0.02, ha="left", y=1.06, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_by_zone():
    c = pd.read_csv(P3 / "emissions_vs_observed_cancellation.csv")
    keys = ["soft", "cong", "nom"]
    zones = ["5 zones", "BE", "FR", "NL", "DE_LU", "GB"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, y in zip(axes, YEARS):
        vals = {k: [float(c[(c.zone == z) & (c.year == y) & (c.model == MODELS[k][3]) & (c.level == "fuel_hour")]
                          ["error_pct_of_obs"].iloc[0]) for z in zones] for k in keys}
        _bars(ax, [z.replace("_", "-") for z in zones], vals, keys)
        ax.set_title(str(y), loc="left", fontweight="bold", fontsize=10)
    axes[0].set_ylabel("CO$_2$ error per fuel per hour,\n% of observed")
    _legend(fig, keys, y=1.04)
    fig.suptitle("Hourly CO$_2$ error by zone (lower = better): BE improves most; FR, GB slightly worse",
                 x=0.02, ha="left", y=1.12, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_symmetry():
    keys = ["soft", "cong", "nom"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharex=True, sharey=True)
    for ax, k in zip(axes, keys):
        up, dn = _hourly(2023, k), _hourly(2023, k, "d-10")
        lab, col = MODELS[k][0], MODELS[k][1]
        if up is None or dn is None:
            ax.set_title(f"{SHORT[k]}\n(no -10 MW run)", fontsize=8.5, loc="left")
            continue
        u, d = up["mef_g_per_kwh"], dn["mef_g_per_kwh"]
        ok = u.notna() & d.notna()
        ax.scatter(u[ok], d[ok], s=4, color=col, alpha=0.15, linewidths=0, rasterized=True)
        ax.plot([0, 1200], [0, 1200], color=INK, lw=0.8, ls="--")
        share = 100 * ((d - u)[ok].abs() > 50).mean()
        ax.set_title(SHORT[k], fontsize=9, loc="left", fontweight="bold")
        ax.text(0.03, 0.95, f"{share:.1f} % of hours > 50 g/kWh apart\nmean +10 MW: {u[ok].mean():.0f}, "
                f"-10 MW: {d[ok].mean():.0f} g/kWh", transform=ax.transAxes, va="top", fontsize=8, color=INK,
                bbox=dict(fc="#fcfcfb", ec="none", alpha=0.9, pad=2))
        ax.set_xlabel("MEF for +10 MW (g/kWh)")
        tidy(ax)
    axes[0].set_ylabel("MEF for -10 MW (g/kWh)")
    for ax in axes:
        ax.set_xlim(-20, 1200)
        ax.set_ylim(-20, 1200)
    fig.suptitle("Adding vs removing 1 MWh, each hour of 2023: on the diagonal = same marginal plant both ways",
                 x=0.02, ha="left", y=1.02, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_be_gas():
    d = pd.read_csv(P3 / "emissions_vs_observed_duration.csv")
    d = d[(d.zone == "BE") & (d.fuel == "gas")]
    keys = ["soft", "cong", "nom"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, y in zip(axes, YEARS):
        e = d[(d.year == y) & (d.model == "observed")]
        ax.plot(e.pct_hours, e.mw / 1000, color=INK, lw=2.6, label="Observed")
        for k in keys:
            e = d[(d.year == y) & (d.model == MODELS[k][3])]
            ax.plot(e.pct_hours, e.mw / 1000, color=MODELS[k][1], lw=2, label=MODELS[k][0])
        ax.set_title(f"Belgian gas (10 CCGTs), {y}", loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel("% of hours at or above")
        ax.set_xlim(0, 100)
        ax.set_ylim(bottom=0)
        tidy(ax)
    axes[0].set_ylabel("Output, GW")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Belgian gas, hours sorted from highest to lowest output: closer to the black line = better",
                 x=0.02, ha="left", y=1.1, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_flows():
    from experiments.phase3_be_imports_check import nominations, physical
    keys = ["soft", "cong", "nom"]
    borders = ["FR", "NL", "DE_LU", "GB"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, y in zip(axes, YEARS):
        ph = physical(y).resample("h").mean()
        nm = nominations(y).resample("h").mean()
        vals = {"nomination": []}
        for k in keys:
            vals[k] = []
        hs = {k: _hourly(y, k) for k in keys}
        for b in borders + ["total"]:
            idx = ph.index.intersection(hs["soft"].index)
            p = ph.loc[idx, borders].sum(axis=1) if b == "total" else ph.loc[idx, b]
            for k in keys:
                m = hs[k].loc[idx, [f"flow_BE-{z}" for z in borders]].sum(axis=1) if b == "total" \
                    else hs[k].loc[idx, f"flow_BE-{b}"]
                vals[k].append(float(m.corr(p)))
            n = nm.reindex(idx)[borders].fillna(0).sum(axis=1) if b == "total" else nm.reindex(idx)[b].fillna(0)
            vals["nomination"].append(float(n.corr(p)))
        _bars(ax, [b.replace("_", "-") for b in borders] + ["BE total"], vals, ["nomination"] + keys, "{:.2f}")
        ax.set_title(str(y), loc="left", fontweight="bold", fontsize=10)
        ax.set_ylim(0, 1.18)
    axes[0].set_ylabel("hourly correlation with the\nphysical flow (1 = perfect)")
    from matplotlib.patches import Patch
    h = [Patch(color=OBS, label="Day-ahead nominations (Elia data)")] + [Patch(color=MODELS[k][1], label=MODELS[k][0])
                                                                       for k in keys]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Belgian border flows vs the real physical flows, hour by hour (higher = better)",
                 x=0.02, ha="left", y=1.16, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_response():
    d = pd.read_csv(P3 / "item5_response_check.csv").set_index(["year", "variant"])
    keys = ["soft", "cong", "nom"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    cats = [("ccgt_hourly_pct", "10 BE CCGTs"), ("net_imports_hourly_pct", "net imports")]
    for ax, y in zip(axes[:2], YEARS):
        vals = {"obs": [d.loc[(y, "observed"), c] for c, _ in cats]}
        vals.update({k: [d.loc[(y, MODELS[k][4]), c] for c, _ in cats] for k in keys})
        _bars(ax, [l for _, l in cats], vals, ["obs"] + keys)
        ax.set_title(f"{y}: share of hourly residual-load changes met", loc="left", fontsize=9, fontweight="bold")
        ax.set_ylim(0, 50)
    axes[0].set_ylabel("%")
    ax = axes[2]
    vals = {k: [100 * d.loc[(y, MODELS[k][4]), "s_marginal"] for y in YEARS] for k in keys}
    _bars(ax, [str(y) for y in YEARS], vals, keys)
    ax.set_title("extra MWh met by BE units (%)", loc="left", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 75)
    _legend(fig, keys, obs=True, y=1.04)
    fig.suptitle("Who responds to Belgian load: hourly swings (left, vs observed) and the marginal MWh (right)",
                 x=0.02, ha="left", y=1.12, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_price_mef():
    from experiments.phase3_coupling_aware_mef import load_year
    keys = ["soft", "cong", "nom"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    mae = {k: [] for k in keys}
    mean = {k: [] for k in keys}
    for y in YEARS:
        ca = load_year(y)
        hs = {k: _hourly(y, k) for k in keys}
        idx = ca.index.intersection(hs["soft"].index)
        imp = {"soft": ca.loc[idx, "p_price"].where(ca.loc[idx, "p_ok"]),
               "cong": hs["cong"].loc[idx, "mc_response_eur_per_mwh"],
               "nom": hs["nom"].loc[idx, "mc_response_eur_per_mwh"]}
        ok = ca.loc[idx, "p_obs"].notna() & pd.concat(imp, axis=1).notna().all(axis=1)
        for k in keys:
            mae[k].append(float((imp[k][ok] - ca.loc[idx, "p_obs"][ok]).abs().mean()))
            mean[k].append(float(hs[k]["mef_g_per_kwh"].mean()))
    _bars(axes[0], [str(y) for y in YEARS], mae, keys)
    axes[0].set_title("Price consistency (information only, not a criterion):\n|cost of serving the extra MWh - "
                      "real BE price|, EUR/MWh", loc="left", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, 80)
    _bars(axes[1], [str(y) for y in YEARS], mean, keys)
    axes[1].set_title("Mean MEF, g CO$_2$/kWh", loc="left", fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, 650)
    _legend(fig, keys, y=1.06)
    fig.tight_layout()
    return fig


def main():
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in (("1_co2_error_levels", fig_levels), ("2_co2_error_by_zone", fig_by_zone),
                    ("3_symmetry", fig_symmetry), ("4_be_gas_duration", fig_be_gas), ("5_flow_agreement", fig_flows),
                    ("6_response_shares", fig_response), ("7_price_and_mef", fig_price_mef)):
        fig = f()
        fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {OUT / name}.png")


if __name__ == "__main__":
    main()

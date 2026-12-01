"""Item 4 figure: dispatch-model CO2 vs observed, all models, zones, fuels and months in one figure.

    python -m visualization_scripts.phase3_emissions_vs_observed

Reads results/phase3/emissions_vs_observed.csv (experiments.phase3_emissions_vs_observed) and writes
results/phase3/emissions_vs_observed.png.
Top: annual CO2 per zone (one panel per zone, own scale): observed generation x model rates, each
model, the whole-zone observed estimate (all plant types) and the reported range (EU ETS NACE 35.11 to
all NACE 35; GB: DESNZ minus NI).
Bottom: where it goes off: model minus observed generation x the same rates, Mt CO2 per month, per
zone x fuel (rows), one block per model; exact annual differences printed right of each row.
"""
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization_scripts.style import GRID, INK, MUTED, SERIES, SURF, apply_style, tidy

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "phase3" / "emissions_vs_observed.csv"
OUT = ROOT / "results" / "phase3" / "emissions_vs_observed.png"
ZONES = ["BE", "FR", "NL", "DE_LU", "GB"]
FUELS = ["gas", "hard_coal", "lignite", "oil"]
FUEL_LABEL = {"gas": "gas", "hard_coal": "hard coal", "lignite": "lignite", "oil": "oil"}
MODELS = {"pypsa_cap7d_soft": ("PyPSA cap7d_soft (default)", SERIES[0]),
          # 30 Nov: BE links anchored on Elia's day-ahead nominations (temp_phase3_log.md "Anchored-BE-flows")
          "pypsa_cap7d_soft_anchor_be_nom": ("PyPSA anchored on BE DA nominations", SERIES[6]),
          "pypsa_cap7d_soft_uc_be": ("PyPSA cap7d_soft + BE unit commitment", SERIES[3]),
          "pypsa_main": ("PyPSA main (uncapped)", SERIES[1]),
          "option_a": ("Option (a), BE merit order", SERIES[2])}


DECK_SKIP = {"pypsa_cap7d_soft_uc_be"}  # 30 Nov deck: unit commitment slide dropped, so its curve is left out


def present(df, skip=()):
    """MODELS entries that have rows in df (the UC variant only once its runs exist), minus `skip`."""
    have = set(df["model"].unique())
    return {m: v for m, v in MODELS.items() if m in have and m not in skip}
OBS_COLOR = "#8a8984"                 # neutral: the reference, not a series
DIV = mcolors.LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
YEARS = (2022, 2023)


def annual_panel(ax, df, zone, skip=()):
    yr = df[(df["period"] == "year") & (df["quantity"] == "co2_mt") & (df["zone"] == zone)]
    bars = [("obs_gen", "Observed generation × model rates", OBS_COLOR)] + \
           [(m, lab, col) for m, (lab, col) in present(df, skip).items()]
    bars = [b for b in bars if not yr[(yr["model"] == b[0]) & (yr["fuel"] == "all_fuels")].empty]
    w = 0.8 / len(bars)
    top = 0
    for i, y in enumerate(YEARS):
        d = yr[yr["year"] == y]
        for j, (m, lab, col) in enumerate(bars):
            v = d[(d["model"] == m) & (d["fuel"] == "all_fuels")]["value"]
            v = float(v.iloc[0])
            x = i + (j - (len(bars) - 1) / 2) * w
            ax.bar(x, v, w * 0.9, color=col, label=lab if i == 0 else None, zorder=2)
            top = max(top, v)
        refs = d[(d["comparison"] == "obs_vs_reported") & (d["model"] == "obs_gen") & (d["fuel"] == "all_fuels")]
        same = refs[refs["reference"].str.startswith("ETS of the 10")]
        if len(same):   # BE: reported emissions of exactly the plants the models dispatch
            sv = float(same["reference_value"].iloc[0])
            ax.plot([i - 0.45, i + 0.45], [sv, sv], color=INK, lw=1.4, ls=(0, (3, 2)), zorder=4,
                    label="Reported, same plants only (BE: ETS of the 10 merit units)" if i == 0 else None)
        refs = refs[~refs["reference"].str.startswith("ETS of the 10")]
        lo, hi = refs["reference_value"].min(), refs["reference_value"].max()
        xl, xr = i - 0.45, i + 0.45
        ax.plot([xl, xr], [hi, hi], color=INK, lw=1.4, zorder=3,
                label="Reported, all power plants (EU ETS NACE 35.11 to all 35; GB DESNZ − NI)" if i == 0 else None)
        if hi - lo > 1e-9:
            ax.plot([xl, xr], [lo, lo], color=INK, lw=1.4, zorder=3)
            ax.fill_between([xl, xr], lo, hi, color=INK, alpha=0.07, lw=0, zorder=1)
        at = d[(d["model"] == "obs_all_types")]["value"]
        if len(at):
            ax.plot(i + 0.47, float(at.iloc[0]), marker="D", ms=5, color=SURF, mec=INK, mew=1.2,
                    zorder=4, clip_on=False, label="Observed, all plant types (incl. CHP/Other)" if i == 0 else None)
            top = max(top, float(at.iloc[0]))
        top = max(top, hi)
    ax.set_xticks(range(len(YEARS)), [str(y) for y in YEARS])
    ax.set_xlim(-0.55, len(YEARS) - 0.4)
    ax.set_ylim(0, top * 1.1)
    ax.set_title(zone.replace("_", "-"), loc="left", fontweight="bold")
    tidy(ax)
    ax.grid(axis="x", visible=False)


def heat_rows(df, model):
    m = df[(df["comparison"] == "model_vs_obs_gen") & (df["model"] == model) & (df["quantity"] == "co2_mt")]
    rows = [(z, f) for z in ZONES for f in FUELS if not m[(m["zone"] == z) & (m["fuel"] == f)].empty
            and m[(m["zone"] == z) & (m["fuel"] == f)][["value", "reference_value"]].abs().to_numpy().sum() > 1e-6]
    months = [f"{y}-{mm:02d}" for y in YEARS for mm in range(1, 13)]
    grid = np.array([[float(m[(m["zone"] == z) & (m["fuel"] == f) & (m["period"] == p)]["diff"].iloc[0])
                      for p in months] for z, f in rows])
    ann = {}
    for z, f in rows:
        for y in YEARS:
            r = m[(m["zone"] == z) & (m["fuel"] == f) & (m["year"] == y) & (m["period"] == "year")].iloc[0]
            ann[(z, f, y)] = (r["diff"], r["err_pct"], r["value"], r["reference_value"])
    return rows, months, grid, ann


def heat_panel(ax, axt, df, model, norm):
    rows, months, grid, ann = heat_rows(df, model)
    im = ax.imshow(grid, aspect="auto", cmap=DIV, norm=norm, interpolation="nearest")
    ax.set_yticks(range(len(rows)), [f"{z.replace('_', '-')}  {FUEL_LABEL[f]}" for z, f in rows])
    ax.set_xticks(range(len(months)), [p[5:] if p[5:] != "01" else f"{p[:4]}\n01" for p in months], fontsize=7)
    for k in range(1, len(rows)):
        if rows[k][0] != rows[k - 1][0]:
            ax.axhline(k - 0.5, color=SURF, lw=2.5)
    ax.axvline(11.5, color=SURF, lw=4)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    label, col = MODELS[model]
    ax.set_title(f"{label}: model − observed generation × same rates (Mt CO₂ per month)",
                 loc="left", fontsize=9, fontweight="bold", color=INK)
    # exact annual numbers
    axt.set_ylim(len(rows) - 0.5, -0.5)
    axt.set_xlim(0, 1)
    axt.axis("off")
    for k, (z, f) in enumerate(rows):
        for c, y in enumerate(YEARS):
            d, e, v, r = ann[(z, f, y)]
            pct = " (n/a)" if not np.isfinite(e) or abs(r) < 0.05 else f" ({e:+.0f} %)"
            axt.text(0.02 + 0.5 * c, k, f"{d:+.2f}{pct}", va="center", fontsize=7.5,
                     color=INK if abs(d) >= 1 else MUTED)
    axt.text(0.02, -1.0, "2022 Mt (%)", fontsize=7.5, color=MUTED, va="bottom")
    axt.text(0.52, -1.0, "2023 Mt (%)", fontsize=7.5, color=MUTED, va="bottom")
    return im


def main():
    apply_style()
    df = pd.read_csv(CSV)
    mon = df[(df["comparison"] == "model_vs_obs_gen") & (df["quantity"] == "co2_mt") & (df["period"] != "year")
             & (df["fuel"] != "all_fuels")]
    lim = float(np.ceil(mon["diff"].abs().quantile(0.99) * 2) / 2)
    norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    models = present(df)
    n_rows = {m: len(heat_rows(df, m)[0]) for m in models}

    fig = plt.figure(figsize=(15, 15.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 3.1], hspace=0.16, top=0.885)
    top = outer[0].subgridspec(1, len(ZONES), wspace=0.32)
    for i, z in enumerate(ZONES):
        ax = fig.add_subplot(top[i])
        annual_panel(ax, df, z)
        if i == 0:
            ax.set_ylabel("Mt CO₂ per year")
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.947), ncol=3, frameon=False, fontsize=8.5)  # legend row

    bottom = outer[1].subgridspec(len(models), 2, height_ratios=[n_rows[m] + 1.2 for m in models],
                                  width_ratios=[5, 1.15], hspace=0.42, wspace=0.02)
    for k, m in enumerate(models):
        im = heat_panel(fig.add_subplot(bottom[k, 0]), fig.add_subplot(bottom[k, 1]), df, m, norm)
    cax = fig.add_axes([0.13, 0.045, 0.35, 0.010])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.outline.set_visible(False)
    cb.set_label(f"Model − observed, Mt CO₂ per month (blue: model emits less, red: more; clipped at ±{lim:g})",
                 fontsize=8, color=INK)
    fig.suptitle("Where the dispatch models go off: CO₂ vs observed generation and reported emissions, 2022–2023",
                 x=0.06, y=0.995, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.06, 0.982, va="top", s="Top: annual totals per zone (own scale). Model scope = dispatchable nuclear, gas, coal, "
             "lignite, oil plants (BE: the 10 merit CCGTs).\nReported ETS also covers CHP and small units fixed in the model, "
             "and CHP heat, hence the gap to the bars.\nBE dashed line = reported emissions of the same 10 plants (matches the grey bar): "
             "model error = coloured bars vs grey bar. Option (a) covers the BE merit units only.", fontsize=8.5, color=MUTED, ha="left")
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    print(f"saved {OUT}")




# ====================================================================== what annual totals hide
RES = ROOT / "results" / "phase3"
YEAR_STYLE = {2022: "-", 2023: "--"}
YEAR_MARK = {2022: "o", 2023: "s"}
ALL_FUELS = ["nuclear", "gas", "hard_coal", "lignite", "oil"]
FUEL_LABEL_ALL = dict(FUEL_LABEL, nuclear="nuclear")


def fig_generation_error(df):
    """Generation error by fuel incl. nuclear (no CO2, so invisible in the CO2 view), TWh per year."""
    g = df[(df["comparison"] == "model_vs_obs_gen") & (df["quantity"] == "generation_twh") & (df["period"] == "year")
           & (df["fuel"] != "all_fuels")]
    rows = [(z, f) for z in ZONES for f in ALL_FUELS if not g[(g["zone"] == z) & (g["fuel"] == f)].empty]
    fig, axes = plt.subplots(1, 2, figsize=(13, 8), sharey=True)
    for ax, y in zip(axes, YEARS):
        d = g[g["year"] == y]
        for k, (z, f) in enumerate(rows):
            if k and rows[k - 1][0] != z:
                ax.axhline(k - 0.5, color=GRID, lw=1)
            mods = present(g)
            for j, (m, (lab, col)) in enumerate(mods.items()):
                r = d[(d["model"] == m) & (d["zone"] == z) & (d["fuel"] == f)]
                if r.empty:
                    continue
                v = float(r["diff"].iloc[0])
                yy = k + (j - (len(mods) - 1) / 2) * 0.66 / max(len(mods) - 1, 1)
                ax.plot([0, v], [yy, yy], color=col, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(v, yy, "o", color=col, ms=6, mec=SURF, mew=1, zorder=3,
                        label=lab if (k == 0 or (z, f) == ("BE", "gas")) else None)
            obs = d[(d["zone"] == z) & (d["fuel"] == f)]["reference_value"].iloc[0]
            ax.text(1.01, k, f"{obs:.1f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=MUTED)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(f"{y}", loc="left", fontweight="bold")
        ax.set_xlabel("Model − observed generation, TWh per year")
        tidy(ax)
        ax.grid(axis="y", visible=False)
        ax.text(1.01, -0.9, "obs. TWh", transform=ax.get_yaxis_transform(), fontsize=7.5, color=MUTED)
    axes[0].set_yticks(range(len(rows)), [f"{z.replace('_', '-')}  {FUEL_LABEL_ALL[f]}" for z, f in rows])
    axes[0].set_ylim(len(rows) - 0.5, -1.2)
    h, l = axes[0].get_legend_handles_labels()
    keep = dict(zip(l, h))
    fig.legend(keep.values(), keep.keys(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Generation error by fuel, including zero-carbon nuclear: what replaces what",
                 x=0.06, ha="left", y=0.99, fontsize=12, fontweight="bold")
    fig.text(0.06, 0.955, "Too much nuclear or lignite and too little gas can leave CO₂ totals near zero. "
             "Right of each panel: observed TWh.", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(top=0.88, wspace=0.12)
    return fig


def fig_cancellation():
    c = pd.read_csv(RES / "emissions_vs_observed_cancellation.csv")
    zones = ["5 zones"] + ZONES
    levels = list(__import__("price_signals.emissions_vs_observed", fromlist=["LEVELS"]).LEVELS)
    labels = ["net\nyear", "per fuel\nyear", "per fuel\nmonth", "per fuel\nhour"]
    fig, axes = plt.subplots(1, len(zones), figsize=(16, 4.8), sharey=True)
    for ax, z in zip(axes, zones):
        for m, (lab, col) in MODELS.items():
            for y in YEARS:
                d = c[(c["zone"] == z) & (c["model"] == m) & (c["year"] == y)].set_index("level")
                if d.empty:
                    continue
                v = d.loc[levels, "error_pct_of_obs"].to_numpy()
                ax.plot(range(4), v, YEAR_STYLE[y], marker=YEAR_MARK[y], color=col, lw=2, ms=6, mec=SURF,
                        label=f"{lab}, {y}")
        ax.set_xticks(range(4), labels, fontsize=7.5)
        ax.set_title(z.replace("_", "-"), loc="left", fontweight="bold")
        tidy(ax)
    axes[0].set_ylabel("CO₂ error, % of observed")
    axes[0].set_ylim(bottom=0)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.9), fontsize=8)
    fig.suptitle("The same CO₂ error measured four ways: annual totals hide most of it",
                 x=0.06, ha="left", y=1.0, fontsize=12, fontweight="bold")
    fig.text(0.06, 0.94, "Sum of absolute errors (model − observed generation × same rates) at each aggregation; "
             "the rise from 'net year' is error that cancels across fuels, months and hours.",
             fontsize=8.5, color=MUTED)
    fig.subplots_adjust(top=0.74, wspace=0.12)
    return fig


def fig_timing():
    """Per zone x fuel: annual error (hollow) vs hourly error (filled); the bar between = error hidden by timing."""
    s = pd.read_csv(RES / "emissions_vs_observed_hourly_stats.csv")
    s = s[(s["quantity"] == "generation_mw") & s["model"].str.startswith("pypsa")]
    keep = s.groupby(["zone", "fuel"])["obs_mean"].min()
    keep = keep[keep > 300].index                       # fuels with a real observed output (> 300 MW mean)
    rows = [(z, f) for z in ZONES for f in ALL_FUELS if (z, f) in keep]
    lim = 100.0
    models = [m for m in present(s) if m.startswith("pypsa")]
    fig, axes = plt.subplots(2, len(models), figsize=(6.5 * len(models), 10), sharey=True, sharex=True)
    for ci, m in enumerate(models):
        lab, col = MODELS[m]
        for ri, y in enumerate(YEARS):
            ax = axes[ri, ci]
            d = s[(s["model"] == m) & (s["year"] == y)].set_index(["zone", "fuel"])
            for k, (z, f) in enumerate(rows):
                if k and rows[k - 1][0] != z:
                    ax.axhline(k - 0.5, color=GRID, lw=1)
                if (z, f) not in d.index:
                    continue
                r = d.loc[(z, f)]
                a, h = abs(r["bias_pct"]), r["nmae_pct"]
                ax.plot([min(a, lim), min(h, lim)], [k, k], color=col, lw=5, alpha=0.25, solid_capstyle="butt", zorder=1)
                ax.plot(min(a, lim), k, "o", ms=7, mfc=SURF, mec=col, mew=1.8, zorder=3, clip_on=False)
                ax.plot(min(h, lim), k, "o", ms=7, color=col, mec=SURF, mew=1, zorder=3, clip_on=False)
                txt = f"{h:.0f}" if h <= lim else f"{h:.0f} →"
                ax.text(min(h, lim) + 2, k, txt, va="center", fontsize=7.5, color=INK)
                if a > lim:
                    ax.text(lim + 2, k - 0.35, f"annual {a:.0f}", va="center", fontsize=6.5, color=MUTED)
            ax.set_xlim(0, lim)
            ax.set_title(f"{lab}, {y}", loc="left", fontweight="bold", fontsize=10)
            tidy(ax)
            ax.grid(axis="y", visible=False)
            if ri == 1:
                ax.set_xlabel("Error, % of the observed mean output")
    axes[0, 0].set_yticks(range(len(rows)), [f"{z.replace('_', '-')}  {FUEL_LABEL_ALL[f]}" for z, f in rows])
    axes[0, 0].set_ylim(len(rows) - 0.5, -0.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", ms=7, mfc=SURF, mec=INK, mew=1.8),
         Line2D([], [], marker="o", ls="", ms=7, color=INK),
         Line2D([], [], color=INK, lw=5, alpha=0.25)]
    fig.legend(h, ["annual error (|model − observed| over the year)", "hourly error (mean of |model − observed| per hour)",
                   "gap = error hidden by timing (cancels within the year)"],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.945), fontsize=8.5)
    fig.suptitle("Right amount, wrong hours: annual vs hourly generation error, per zone × fuel",
                 x=0.06, ha="left", y=0.995, fontsize=12, fontweight="bold")
    fig.text(0.06, 0.965, "Long bar with a hollow dot near 0 = the yearly total is right but the hours are wrong. "
             "Fuels with observed mean output > 300 MW. Number = hourly error %.", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(top=0.9, hspace=0.18, wspace=0.08)
    return fig


def fig_gas_share():
    g = pd.read_csv(RES / "emissions_vs_observed_gas_share.csv")
    months = [f"{y}-{mm:02d}" for y in YEARS for mm in range(1, 13)]
    fig, axes = plt.subplots(1, len(ZONES), figsize=(16, 4.6))
    series = [("observed", "Observed", INK, "-", 2.6)] + \
             [(m, lab, col, "-" if m != "option_a" else "--", 1.8) for m, (lab, col) in MODELS.items()]
    for ax, z in zip(axes, ZONES):
        col_name, scale = ("gas_twh", 1) if z == "BE" else ("gas_share", 100)
        for m, lab, col, ls, lw in series:
            d = g[(g["zone"] == z) & (g["model"] == m)].set_index("period").reindex(months)
            if d[col_name].isna().all():
                continue
            ax.plot(range(len(months)), scale * d[col_name], ls, color=col, lw=lw, label=lab)
        if z == "BE":
            ax.set_ylabel("BE merit-unit gas generation, TWh per month")
            ax.set_title("BE (gas TWh)", loc="left", fontweight="bold")
            ax.set_ylim(bottom=0)
        else:
            ax.set_title(z.replace("_", "-"), loc="left", fontweight="bold")
            ax.set_ylim(0, 105)
        ax.axvline(11.5, color=GRID, lw=1)
        ax.set_xticks([0, 6, 12, 18], ["Jan\n2022", "Jul", "Jan\n2023", "Jul"], fontsize=7.5)
        tidy(ax)
    axes[1].set_ylabel("Gas share of fossil generation, %")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.9), fontsize=8.5)
    fig.suptitle("Fuel switch: monthly gas share of fossil generation, model vs observed",
                 x=0.06, ha="left", y=1.0, fontsize=12, fontweight="bold")
    fig.text(0.06, 0.94, "Gas / (gas + hard coal + lignite + oil). Which fossil fuel runs decides which one is "
             "marginal, so this is the error that reaches the MEF. BE: the 10 merit units are all gas, so its panel shows gas TWh per month.",
             fontsize=8.5, color=MUTED)
    fig.subplots_adjust(top=0.74, wspace=0.28)
    return fig


def fig_duration():
    """Gas duration curves per zone: share of hours (x) at or above an output (y), observed vs models."""
    d = pd.read_csv(RES / "emissions_vs_observed_duration.csv")
    d = d[d["fuel"] == "gas"]
    fig, axes = plt.subplots(2, len(ZONES), figsize=(16, 7.5), sharex=True)
    series = [("observed", "Observed", INK, "-", 2.6)] + \
             [(m, lab, col, "-" if m != "option_a" else "--", 1.8) for m, (lab, col) in MODELS.items()]
    for ri, y in enumerate(YEARS):
        for ci, z in enumerate(ZONES):
            ax = axes[ri, ci]
            for m, lab, col, ls, lw in series:
                e = d[(d["year"] == y) & (d["zone"] == z) & (d["model"] == m)]
                if e.empty:
                    continue
                ax.plot(e["pct_hours"], e["mw"] / 1000, ls, color=col, lw=lw, label=lab)
            ax.set_title(f"{z.replace('_', '-')} gas, {y}", loc="left", fontweight="bold", fontsize=10)
            ax.set_ylim(bottom=0)
            ax.set_xlim(0, 100)
            tidy(ax)
            if ci == 0:
                ax.set_ylabel("Output, GW")
            if ri == 1:
                ax.set_xlabel("% of hours at or above")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.935), fontsize=8.5)
    fig.suptitle("Shape of hourly gas dispatch: duration curves, model vs observed",
                 x=0.06, ha="left", y=0.995, fontsize=12, fontweight="bold")
    fig.text(0.06, 0.96, "Each curve sorts a year's hourly gas output from highest to lowest. A model curve that is steeper "
             "than observed and hits 0 early switches the fleet on and off where the real fleet keeps running "
             "(BE: the 10 merit CCGTs).", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(top=0.86, hspace=0.3, wspace=0.22)
    return fig


def main_extra():
    apply_style()
    df = pd.read_csv(CSV)
    for name, fig in (("generation_error", fig_generation_error(df)), ("cancellation", fig_cancellation()),
                      ("timing", fig_timing()), ("gas_share", fig_gas_share()),
                      ("duration", fig_duration())):
        out = RES / f"emissions_vs_observed_{name}.png"
        fig.savefig(out, dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out}")


# ====================================================================== 30 Nov deck: split / zoomed versions
DECK_DIR = ROOT / "results" / "deck_figures_1130"


def _heat_norm(df):
    mon = df[(df["comparison"] == "model_vs_obs_gen") & (df["quantity"] == "co2_mt") & (df["period"] != "year")
             & (df["fuel"] != "all_fuels")]
    lim = float(np.ceil(mon["diff"].abs().quantile(0.99) * 2) / 2)
    return lim, mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)


def deck_annual(df):
    """Top row of the item-4 figure only: annual CO2 per zone, without the UC variant."""
    fig, axes = plt.subplots(1, len(ZONES), figsize=(15, 4.6))
    for i, (ax, z) in enumerate(zip(axes, ZONES)):
        annual_panel(ax, df, z, skip=DECK_SKIP)
        if i == 0:
            ax.set_ylabel("Mt CO₂ per year")
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.text(0.06, -0.04, "Model scope = dispatchable nuclear, gas, coal, lignite, oil plants (BE: the 10 merit CCGTs). "
             "Reported ETS also covers CHP, small units and CHP heat, hence the gap to the bars.",
             fontsize=8.5, color=MUTED, ha="left")
    fig.subplots_adjust(top=0.78, wspace=0.32)
    return fig


def deck_monthly(df):
    """Monthly model - observed heatmaps per zone x fuel, one block per model (no UC variant)."""
    lim, norm = _heat_norm(df)
    models = present(df, DECK_SKIP | {"pypsa_main"})        # 30 Nov: 4 blocks unreadable on a slide; main = sensitivity
    n_rows = {m: len(heat_rows(df, m)[0]) for m in models}
    fig = plt.figure(figsize=(16, 0.2 * sum(n_rows.values()) + 2.6))
    g = fig.add_gridspec(len(models), 2, height_ratios=[n_rows[m] + 1.2 for m in models],
                         width_ratios=[5, 1.15], hspace=0.55, wspace=0.02, top=0.95, bottom=0.17)
    for k, m in enumerate(models):
        im = heat_panel(fig.add_subplot(g[k, 0]), fig.add_subplot(g[k, 1]), df, m, norm)
    cax = fig.add_axes([0.13, 0.05, 0.35, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.outline.set_visible(False)
    cb.set_label(f"Model − observed, Mt CO₂ per month (blue: model emits less, red: more; clipped at ±{lim:g})",
                 fontsize=8.5, color=INK)
    return fig


def deck_duration(panels=(("BE", 2022), ("NL", 2022))):
    """Two gas duration-curve panels, large, without the UC variant."""
    d = pd.read_csv(RES / "emissions_vs_observed_duration.csv")
    d = d[d["fuel"] == "gas"]
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 4.6))
    series = [("observed", "Observed", INK, "-", 3.0)] + \
             [(m, lab, col, "-" if m != "option_a" else "--", 2.2) for m, (lab, col) in present(d, DECK_SKIP).items()]
    for ax, (z, y) in zip(axes, panels):
        for m, lab, col, ls, lw in series:
            e = d[(d["year"] == y) & (d["zone"] == z) & (d["model"] == m)]
            if not e.empty:
                ax.plot(e["pct_hours"], e["mw"] / 1000, ls, color=col, lw=lw, label=lab)
        ax.set_title(f"{z.replace('_', '-')} gas, {y}", loc="left", fontweight="bold", fontsize=12)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of hours at or above")
        tidy(ax)
    axes[0].set_ylabel("Output, GW")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=10)
    fig.subplots_adjust(top=0.82, wspace=0.18)
    return fig


def deck_cancellation(zones=("5 zones", "BE"), models=("pypsa_cap7d_soft", "pypsa_cap7d_soft_anchor_be_nom", "option_a")):
    """Error at four aggregation levels, few panels, plain-word levels (30 Nov deck)."""
    c = pd.read_csv(RES / "emissions_vs_observed_cancellation.csv")
    levels = list(__import__("price_signals.emissions_vs_observed", fromlist=["LEVELS"]).LEVELS)
    labels = ["all fuels\ntogether,\nwhole year", "each fuel\nseparately,\nwhole year",
              "each fuel,\neach month", "each fuel,\neach hour"]
    fig, axes = plt.subplots(1, len(zones), figsize=(12, 4.6), sharey=True)
    for ax, z in zip(axes, zones):
        for m in models:
            lab, col = MODELS[m]
            for y in YEARS:
                d = c[(c["zone"] == z) & (c["model"] == m) & (c["year"] == y)].set_index("level")
                if d.empty:
                    continue
                v = d.loc[levels, "error_pct_of_obs"].to_numpy()
                ax.plot(range(4), v, YEAR_STYLE[y], marker=YEAR_MARK[y], color=col, lw=2.4, ms=7, mec=SURF,
                        label=f"{lab}, {y}")
                if m == "pypsa_cap7d_soft" and y == 2022:       # the year the slide text quotes
                    for k in range(4):
                        ax.annotate(f"{v[k]:.1f} %" if v[k] < 10 else f"{v[k]:.0f} %", (k, v[k]),
                                    textcoords="offset points", xytext=(0, 10) if k < 3 else (-10, -4),
                                    ha="center" if k < 3 else "right", fontsize=10,
                                    color=col, fontweight="bold")
        ax.set_xticks(range(4), labels, fontsize=9)
        ax.set_title("All 5 zones" if z == "5 zones" else z.replace("_", "-"), loc="left", fontweight="bold", fontsize=12)
        tidy(ax)
    axes[0].set_ylabel("CO₂ error, % of observed")
    axes[0].set_ylim(bottom=0)
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.subplots_adjust(top=0.80, wspace=0.12)
    return fig


def main_deck():
    apply_style()
    df = pd.read_csv(CSV)
    DECK_DIR.mkdir(parents=True, exist_ok=True)
    for name, fig in (("item4_annual", deck_annual(df)), ("item4_monthly", deck_monthly(df)),
                      ("item4_duration", deck_duration()), ("item4_cancellation", deck_cancellation())):
        out = DECK_DIR / f"d30_{name}.png"
        fig.savefig(out, dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
    main_extra()
    main_deck()

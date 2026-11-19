"""Phase 3 option (c): figures for the 5-zone PyPSA results and the G2 validation
(temp_phase3_log.md 5.88-5.99). Static PNGs for the update meeting / thesis.

    python -m visualization_scripts.phase3_pypsa_figures [--out results/phase3/pypsa_figures]

Reads results/phase3/pypsa_validation.csv, the hourly/dispatch results of the two PyPSA
variants (uncapped "main", soft cap "cap7d_soft"), data/pypsa_inputs/{year}/, option (a)'s
results/phase3/grid_signals_{year}_hourly.csv and, for figure 5, the ENTSO-E / Elexon
generation files (local only). Writes:
  1_scorecard.png       G2 tests per variant and year, pass / fail
  2_import_share.png    daily import share: option (a), both variants, observed +/- 10 pp
  3_prices.png          daily load-weighted 5-zone price, model vs observed (7-day mean)
  4_flows.png           annual net flow on each Belgian border, model vs observed
  5_generation.png      model generation as % of observed, key zone-fuels
  6_response.png        where an extra MW of Belgian demand comes from, by zone
  7_mef_profile.png     mean MEF by hour of day: option (a) vs both variants
Encoding (same in every figure): observed = ink, solid / filled circle; uncapped = slot 1
(blue, circle); soft cap = slot 2 (orange, diamond); option (a) = slot 3 (aqua, dashed /
square). Slots 1-3 validated (dataviz validate_palette.js, light): all checks pass; aqua
is below 3:1 contrast, so every series is also labelled and has its own marker/line.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import pypsa_validation as pv
from visualization_scripts.style import GRID, INK, MUTED, SERIES, apply_style, plt, tidy

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3"
YEARS = (2022, 2023)
VAR = {"main": dict(label="5-zone, uncapped", color=SERIES[0], marker="o", ls="-"),
       "cap7d_soft": dict(label="5-zone, soft cap", color=SERIES[1], marker="D", ls="-")}
OBS = dict(label="Observed", color=INK, marker="o", ls="-")
OPT_A = dict(label="Option (a), Belgium only", color=SERIES[2], marker="s", ls="--")
FAIL_BG, PASS_BG = "#d03b3b", "#0ca30c"    # status critical / good (tints only, with icon + text)
ZONE_NAME = {"BE": "Belgium", "FR": "France", "NL": "Netherlands", "DE_LU": "Germany-Lux.", "GB": "Great Britain"}


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def hourly(year, v):
    return _read(RES / "pypsa" / f"{year}_d10_floor_cost-main_pmax-{v}_link-0.99_hourly.csv")


def dispatch(year, v):
    return pd.read_parquet(RES / "pypsa" / f"{year}_d10_floor_cost-main_pmax-{v}_link-0.99_dispatch.parquet")


def inputs(year, name):
    return _read(ROOT / "data" / "pypsa_inputs" / str(year) / f"{name}.csv")


def save(fig, out: Path, name: str):
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / name}")


def title(fig, main, sub, width=125):
    """Bold message title + wrapped muted subtitle in a fixed band above the axes."""
    import textwrap
    sub = "\n".join(textwrap.wrap(sub, width))
    h = fig.get_figheight()
    band = 0.45 + 0.17 * (sub.count("\n") + 1)                  # inches
    fig.tight_layout(rect=(0, 0, 1, 1 - band / h))
    fig.text(0.01, 1 - 0.12 / h, main, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.text(0.01, 1 - 0.42 / h, sub, ha="left", va="top", fontsize=8.5, color=MUTED, linespacing=1.3)


# ---------------------------------------------------------------- 1 scorecard
def fig_scorecard(val: pd.DataFrame, out: Path):
    v = val.set_index(["variant", "year", "item"])
    rows = [("Prices: median hourly error, 5 zones", "mae"),
            ("Prices: daily load-weighted SMAPE", "smape"),
            *[(f"Flows: BE-{b.split('-', 1)[1].replace('_LU', '')} direction", b) for b in pv.BE_BORDERS],
            ("Import share (day to day)", "import")]
    cols = [(var, y) for var in ("main", "cap7d_soft") for y in YEARS]

    def cell(var, y, key):
        g = lambda it: v.loc[(var, y, it)]  # noqa: E731
        if key == "mae":
            r = g("mae_median_5_zones")
            return f"{r.value:.0f} EUR/MWh", (None if y == 2022 else bool(r["pass"])), "limit 21 (2023 only)"
        if key == "smape":
            r = g("smape_daily_load_weighted")
            return f"{r.value:.1f} %", bool(r["pass"]), "limit 21 %"
        if key == "import":
            m, o = g("daily_import_share_model"), g("daily_import_share_observed")
            return f"{m.value:.0f} % (obs {o.value:.0f} %)", bool(m["pass"]), "within ±10 pp"
        s, n = g(f"sign_pct_{key}"), g(f"annual_net_twh_{key}")
        obs = float(str(n.threshold).split()[-1])
        return (f"{s.value:.0f} % h, {n.value:+.1f} TWh (obs {obs:+.1f})", bool(s["pass"]) and bool(n["pass"]),
                "> 50 % of hours + annual sign")

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_axis_off()
    nr, nc = len(rows) + 1, len(cols)
    x0, cw, rh = 0.30, 0.175, 1 / (nr + 1)
    for j, (var, y) in enumerate(cols):
        ax.text(x0 + (j + 0.5) * cw, 1 - rh * 0.5, f"{VAR[var]['label']}\n{y}", ha="center", va="center",
                fontsize=8.5, fontweight="bold", transform=ax.transAxes)
    for i, (lab, key) in enumerate(rows):
        yc = 1 - rh * (i + 1.5)
        rule = cell("main", 2022, key)[2]
        ax.text(0.0, yc, f"{lab}\n", ha="left", va="center", fontsize=8.5, transform=ax.transAxes)
        ax.text(0.0, yc - rh * 0.18, rule, ha="left", va="center", fontsize=7.5, color=MUTED, transform=ax.transAxes)
        for j, (var, y) in enumerate(cols):
            txt, ok, _ = cell(var, y, key)
            xc = x0 + (j + 0.5) * cw
            if ok is not None:
                ax.add_patch(plt.Rectangle((x0 + j * cw + 0.004, yc - rh * 0.45), cw - 0.008, rh * 0.9,
                                           transform=ax.transAxes, color=PASS_BG if ok else FAIL_BG, alpha=0.12, lw=0))
            mark = "" if ok is None else ("pass  " if ok else "fail  ")
            ax.text(xc, yc + rh * 0.13, mark.strip() or "not tested", ha="center", va="center", fontsize=8,
                    fontweight="bold", color=INK if ok is not None else MUTED, transform=ax.transAxes)
            ax.text(xc, yc - rh * 0.17, txt, ha="center", va="center", fontsize=7, color=INK, transform=ax.transAxes)
    yv = 1 - rh * (nr + 0.5)
    verdict = pv.g2_verdict(val)
    ax.text(0.0, yv, "Gate G2 (every test, both years)", ha="left", va="center", fontsize=9, fontweight="bold",
            transform=ax.transAxes)
    for k, var in enumerate(("main", "cap7d_soft")):
        ok = bool(verdict.get(var, False))
        ax.text(x0 + (2 * k + 1) * cw, yv, ("PASS" if ok else "FAIL") + f" - {VAR[var]['label']}",
                ha="center", va="center", fontsize=9, fontweight="bold", transform=ax.transAxes)
    ax.plot([0, 1], [1 - rh, 1 - rh], color=GRID, lw=0.8, transform=ax.transAxes)
    ax.plot([0, 1], [1 - rh * nr, 1 - rh * nr], color=GRID, lw=0.8, transform=ax.transAxes)
    title(fig, "Neither 5-zone variant passes the validation gate",
          "Thresholds fixed before the metrics were computed")
    save(fig, out, "1_scorecard.png")


# ---------------------------------------------------------------- 2 import share
def fig_import(val: pd.DataFrame, out: Path):
    v = val.set_index(["variant", "year", "item"])["value"]
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    for i, y in enumerate(YEARS):
        yc = 1 - i
        obs = v[("main", y, "daily_import_share_observed")]
        ax.fill_betweenx([yc - 0.3, yc + 0.3], obs - 10, obs + 10, color=GRID, lw=0, zorder=0)
        ax.plot([0, 100], [yc, yc], color=GRID, lw=0.8, zorder=1)
        pts = [(0.0, OPT_A, "Option (a): imports fixed"),
               (v[("cap7d_soft", y, "daily_import_share_model")], VAR["cap7d_soft"], "soft cap"),
               (obs, OBS, "observed"),
               (v[("main", y, "daily_import_share_model")], VAR["main"], "uncapped")]
        for k, (x, st, lab) in enumerate(pts):
            ax.scatter(x, yc, s=70, color=st["color"], marker=st["marker"], zorder=3, edgecolor="white", linewidth=1.5)
            ax.annotate(f"{lab}\n{x:.0f} %", (x, yc), xytext=(0, 12 if k % 2 == 0 else -24), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK)
    ax.set_yticks([1, 0], [str(y) for y in YEARS])
    ax.set_ylim(-0.9, 1.7)
    ax.set_xlim(-5, 100)
    ax.set_xlabel("Share of day-to-day changes in Belgian residual load met by net imports (%)")
    tidy(ax)
    ax.grid(axis="y", visible=False)
    title(fig, "The observed import share lies between the two 5-zone variants",
          "Same regression on model output and on data; option (a) has 0 % by construction. "
          "Grey band = observed ± 10 pp (pass zone)")
    save(fig, out, "2_import_share.png")


# ---------------------------------------------------------------- 3 prices
def fig_prices(val: pd.DataFrame, out: Path):
    v = val.set_index(["variant", "year", "item"])["value"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=False)
    for ax, y in zip(axes, YEARS):
        bal, da = inputs(y, "balance"), inputs(y, "da_prices_observed")
        load = pd.DataFrame({z: bal[f"{z}|load"] for z in pv.ZONES})
        hs = {var: hourly(y, var) for var in VAR}
        ok = pv.no_slack(hs["main"]) & pv.no_slack(hs["cap7d_soft"])           # slack hours price at -/+1e5
        idx = ok.index[ok]
        series = {"obs": pv.load_weighted_daily(da.loc[idx, list(pv.ZONES)], load.loc[idx])}
        for var, h in hs.items():
            series[var] = pv.load_weighted_daily(pd.DataFrame({z: h.loc[idx, f"price_{z}"] for z in pv.ZONES}),
                                                 load.loc[idx])
        for key, st in (("obs", OBS), ("main", VAR["main"]), ("cap7d_soft", VAR["cap7d_soft"])):
            s = series[key]
            s.index = pd.to_datetime(s.index)
            lab = st["label"] if key == "obs" else f"{st['label']} (SMAPE {v[(key, y, 'smape_daily_load_weighted')]:.0f} %)"
            ax.plot(s.index, s.rolling(7, center=True, min_periods=4).mean(), color=st["color"], lw=2 if key == "obs" else 1.6,
                    ls=st["ls"], label=lab)
        ax.set_ylabel("EUR/MWh")
        ax.set_title(str(y), loc="left", fontsize=9, fontweight="bold")
        tidy(ax)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    title(fig, "The soft cap fixes the 2022 crisis prices; both variants track 2023",
          "Load-weighted average day-ahead price of the 5 zones, 7-day mean; slack hours left out")
    save(fig, out, "3_prices.png")


# ---------------------------------------------------------------- 4 flows
def fig_flows(val: pd.DataFrame, out: Path):
    v = val.set_index(["variant", "year", "item"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    borders = list(pv.BE_BORDERS)
    for ax, y in zip(axes, YEARS):
        for i, b in enumerate(borders):
            obs = float(str(v.loc[("main", y, f"annual_net_twh_{b}")].threshold).split()[-1])
            vals = [(obs, OBS), (v.loc[("main", y, f"annual_net_twh_{b}")].value, VAR["main"]),
                    (v.loc[("cap7d_soft", y, f"annual_net_twh_{b}")].value, VAR["cap7d_soft"])]
            lo, hi = min(x for x, _ in vals), max(x for x, _ in vals)
            ax.plot([lo, hi], [i, i], color=GRID, lw=2.5, zorder=1)
            for x, st in vals:
                ax.scatter(x, i, s=60, color=st["color"], marker=st["marker"], zorder=3, edgecolor="white",
                           linewidth=1.5, label=st["label"] if i == 0 else None)
            wrong = [st["label"] for x, st in vals[1:] if np.sign(x) != np.sign(obs)]
            if wrong:
                ax.annotate("wrong direction: " + ", ".join(w.replace("5-zone, ", "") for w in wrong), ((lo + hi) / 2, i),
                            xytext=(0, -14), textcoords="offset points", ha="center", fontsize=7, color=INK)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(len(borders)), [f"BE - {b.split('-', 1)[1].replace('_LU', '')}" for b in borders])
        ax.set_ylim(len(borders) - 0.4, -0.6)
        ax.set_xlabel("Annual net flow (TWh); + = Belgium exports")
        ax.set_title(str(y), loc="left", fontsize=9, fontweight="bold")
        tidy(ax)
        ax.grid(axis="y", visible=False)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.3), ncol=3)
    title(fig, "Belgian border flows: right direction except BE-NL in 2023 (both variants)",
          "Annual net physical flow per border, model vs ENTSO-E; the 2023 BE-NL error is consistent with "
          "the NL data gap (NL balance residual -11.5 %)")
    save(fig, out, "4_flows.png")


# ---------------------------------------------------------------- 5 generation
ITEMS = [("FR", "nuclear"), ("DE_LU", "lignite"), ("DE_LU", "hard_coal"), ("FR", "oil"),
         ("BE", "gas"), ("DE_LU", "gas"), ("NL", "gas"), ("GB", "gas")]
FUEL_TYPE = {"nuclear": "Nuclear", "lignite": "Fossil Brown coal/Lignite", "hard_coal": "Fossil Hard coal",
             "gas": "Fossil Gas", "oil": "Fossil Oil"}


def observed_twh(year: int) -> dict:
    from price_signals import fuel_prices as fp
    from price_signals import zone_inputs as zi
    from price_signals import dispatch_model as dm
    from price_signals.units import load_units
    idx = fp.hourly_index(year)
    out = {}
    for zone in ("FR", "NL", "DE_LU"):
        gen = zi.entsoe_generation(zone, year, idx)[0]
        for z, f in ITEMS:
            if z == zone and FUEL_TYPE[f] in gen:
                out[(z, f)] = gen[FUEL_TYPE[f]].sum() / 1e6
    fh = zi.gb_fuelhh(year, idx)[0]
    fh = fh[[c for c in fh if not c.startswith("INT")]]
    gb = fh.T.groupby(lambda c: zi.GB_FUELHH_TYPES[c]).sum().T
    out[("GB", "gas")] = gb["Fossil Gas"].sum() / 1e6
    units = load_units(year, method="measured")
    merit = units[units["role"] == "merit"].reset_index(drop=True)
    out[("BE", "gas")] = dm.load_unit_generation(year, merit).reindex(idx).fillna(0.0).sum().sum() / 1e6
    return out


def model_twh(year: int, var: str) -> pd.Series:
    tr = pd.read_csv(ROOT / "data" / "pypsa_inputs" / str(year) / "tranches.csv").set_index("id")
    d = dispatch(year, var)
    base = pd.Index([c.removesuffix("|above_cap") for c in d.columns])
    keep = base.isin(tr.index)
    d, base = d.loc[:, keep], base[keep]
    s = d.sum() / 1e6
    s.index = pd.MultiIndex.from_arrays([tr.loc[base, "zone"].to_numpy(), tr.loc[base, "fuel"].to_numpy()])
    return s.groupby(level=[0, 1]).sum()


def fig_generation(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), sharex=True)
    for ax, y in zip(axes, YEARS):
        obs = observed_twh(y)
        mods = {var: model_twh(y, var) for var in VAR}
        labels = []
        for i, (z, f) in enumerate(ITEMS):
            o = obs[(z, f)]
            vals = [(100 * mods[var].get((z, f), 0.0) / o, VAR[var]) for var in VAR]
            lo, hi = min(min(x for x, _ in vals), 100), max(max(x for x, _ in vals), 100)
            ax.plot([lo, min(hi, 250)], [i, i], color=GRID, lw=2.5, zorder=1)
            for x, st in vals:
                ax.scatter(min(x, 250), i, s=55, color=st["color"], marker=st["marker"], zorder=3, edgecolor="white",
                           linewidth=1.5, label=st["label"] if i == 0 else None)
            off = [f"{st['label'].replace('5-zone, ', '')} {x:.0f} %" for x, st in vals if x > 250]
            if off:
                ax.annotate("off scale: " + ", ".join(off), (250, i), xytext=(-10, 9), textcoords="offset points",
                            ha="right", fontsize=7)
            star = " *" if z == "NL" else ""
            labels.append(f"{ZONE_NAME[z]} {f.replace('_', ' ')}{star}\n(obs {o:.0f} TWh)")
        ax.axvline(100, color=INK, lw=1.2)
        ax.set_yticks(range(len(ITEMS)), labels, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 260)
        ax.set_xlabel("Model generation as % of observed (100 % = observed)")
        ax.set_title(str(y), loc="left", fontsize=9, fontweight="bold")
        tidy(ax)
        ax.grid(axis="y", visible=False)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    fig.text(0.01, -0.02, "BE gas = the 10 merit CCGTs (ENTSO-E per unit). * NL observed from ENTSO-E, which "
             "under-reports NL gas (31-38 TWh booked as 'Other').", fontsize=7, color=MUTED)
    title(fig, "Without the cap, cheap capacity abroad runs too much and gas too little",
          "The trailing cap brings FR nuclear, DE lignite and BE gas close to observed; observed = ENTSO-E / Elexon")
    save(fig, out, "5_generation.png")


# ---------------------------------------------------------------- 6 response
def fig_response(out: Path):
    from price_signals.response_shares import border_shares, response_shares
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharex=True, sharey=True)
    zones = list(pv.ZONES)
    for ax, y in zip(axes, YEARS):
        # observed band per row (hourly to daily changes): BE = the 10 CCGTs, others = net import over that border
        obs = border_shares(y)
        obs.loc["BE"] = response_shares(y).loc["10 CCGTs"]
        model_r = {}
        for var, st in VAR.items():
            h = hourly(y, var)
            r = [h[[c for c in h if c.startswith(f"resp_{z}_")]].sum(axis=1).mean() * 100 for z in zones]
            model_r[var] = r
            ax.scatter(r, range(len(zones)), s=60, color=st["color"], marker=st["marker"], zorder=3,
                       edgecolor="white", linewidth=1.5, label=st["label"])
            ax.annotate(f"{r[0]:.0f} %", (r[0], 0), xytext=(-6, 8) if var == "main" else (6, 8),
                        textcoords="offset points", ha="right" if var == "main" else "left", fontsize=7)
        ax.scatter([100], [0], s=60, color=OPT_A["color"], marker=OPT_A["marker"], zorder=3, edgecolor="white",
                   linewidth=1.5, label="Option (a): 100 % Belgian gas")
        for i, z in enumerate(zones):
            lo, hi = sorted(obs.loc[z, ["hourly", "daily"]])
            mid, half = (lo + hi) / 2, max((hi - lo) / 2, 0.6)        # keep a near-zero band visible
            ax.fill_betweenx([i - 0.3, i + 0.3], mid - half, mid + half, color=MUTED, alpha=0.3, lw=0, zorder=0,
                             label="Observed (hourly to daily changes)" if i == 0 else None)
            x = max([hi] + ([] if z == "BE" else [model_r[v][i] for v in VAR])) + 3
            txt = f"{lo:.0f} %" if round(lo) == round(hi) else f"{lo:.0f} to {hi:.0f} %"
            ax.text(x, i, f"obs. {txt}", va="center", fontsize=7, color=MUTED)
        ax.set_yticks(range(len(zones)), [ZONE_NAME[z] for z in zones])
        ax.set_ylim(len(zones) - 0.5, -0.6)
        ax.set_xlim(-10, 105)
        ax.set_xlabel("Share of an extra MW of Belgian demand supplied (%)")
        ax.set_title(str(y), loc="left", fontsize=9, fontweight="bold")
        tidy(ax)
        ax.grid(axis="y", visible=False)
    title(fig, "Where an extra MW in Belgium comes from: mostly abroad in the 5-zone model",
          "Mean hourly response to +10 MW of Belgian demand. Observed (grey) = share of a change in Belgian "
          "residual demand met by the 10 CCGTs (Belgium row) or by the net physical import over that border "
          "(other rows; a border flow, not that country's own generation)", width=150)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    save(fig, out, "6_response.png")


# ---------------------------------------------------------------- 7 MEF profile
def fig_mef(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, y in zip(axes, YEARS):
        a = pd.read_csv(RES / f"grid_signals_{y}_hourly.csv", index_col="datetime_utc")
        a.index = pd.to_datetime(a.index, utc=True)
        series = [(a["mef_g_per_kwh"], OPT_A)] + [(hourly(y, var)["mef_g_per_kwh"], st) for var, st in VAR.items()]
        for s, st in series:
            prof = s.groupby(s.index.tz_convert("Europe/Brussels").hour).mean()
            ax.plot(prof.index, prof.values, color=st["color"], ls=st["ls"], lw=1.8, marker=st["marker"], ms=3.5,
                    label=f"{st['label']} (mean {s.mean():.0f})")
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of day (Brussels)")
        ax.set_title(str(y), loc="left", fontsize=9, fontweight="bold")
        tidy(ax)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    axes[0].set_ylabel("Mean MEF (g CO₂/kWh)")
    axes[0].set_ylim(bottom=0)
    title(fig, "Including imports raises the MEF: foreign coal and lignite respond",
          "Mean marginal emission factor by hour; option (a) = Belgian CCGT merit order (main), "
          "5-zone variants = comparison / bounds")
    save(fig, out, "7_mef_profile.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "pypsa_figures"))
    ap.add_argument("--validation", default=str(RES / "pypsa_validation.csv"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    val = pd.read_csv(args.validation)
    fig_scorecard(val, out)
    fig_import(val, out)
    fig_prices(val, out)
    fig_flows(val, out)
    fig_generation(out)
    fig_response(out)
    fig_mef(out)


if __name__ == "__main__":
    main()

"""Data-based 5-zone MEF vs the model MEFs, by hour of day and season (2022, 2023).

Reads results/phase3/empirical_mef_profiles.csv and empirical_mef_summary.csv
(python -m experiments.phase3_empirical_mef). Run from the repo root:
    python -m visualization_scripts.phase3_empirical_mef [--out results/phase3]
Output: empirical_mef_profiles.png

Encoding as the other Phase 3 figures: ink = data-based (observed), aqua = option (a),
orange = PyPSA soft cap, blue = PyPSA uncapped.
"""
import argparse
from pathlib import Path

import pandas as pd

from visualization_scripts.style import INK, MUTED, SERIES, apply_style, plt, tidy

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3"
LINES = [  # column, label, colour, style
    ("mef_g_per_kwh", "data-based (5-zone ΔCO₂ / Δresidual demand)", INK, "-"),
    ("option_a", "option (a): Belgian merit order", SERIES[2], "-"),
    ("pypsa_soft", "PyPSA 5-zone, soft cap", SERIES[1], "-"),
    ("pypsa_main", "PyPSA 5-zone, uncapped", SERIES[0], "--"),
]


def title(fig, main, sub, width=125):
    """Title band of fixed height in inches + wrapped subtitle (as progress_figures.title)."""
    import textwrap
    sub = "\n".join(textwrap.wrap(sub, width))
    h = fig.get_figheight()
    band = 0.45 + 0.17 * (sub.count("\n") + 1)
    fig.tight_layout(rect=(0, 0, 1, 1 - band / h))
    fig.text(0.01, 1 - 0.12 / h, main, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.text(0.01, 1 - 0.42 / h, sub, ha="left", va="top", fontsize=8.5, color=MUTED, linespacing=1.3)


SEASONS = [("DJF", "winter (Dec–Feb)"), ("MAM", "spring"), ("JJA", "summer"), ("SON", "autumn")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    p = pd.read_csv(RES / "empirical_mef_profiles.csv")
    s = pd.read_csv(RES / "empirical_mef_summary.csv").set_index(["year", "model"])
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, sharey=True)
    for r, year in enumerate((2022, 2023)):
        for c, (key, name) in enumerate(SEASONS):
            ax = axes[r, c]
            d = p[(p.year == year) & (p.season == key)].sort_values("hour")
            for col, label, colour, ls in LINES:
                if col in d:
                    ax.plot(d["hour"], d[col], color=colour, ls=ls, lw=2 if col == "mef_g_per_kwh" else 1.6,
                            label=label)
            ax.set_title(f"{year}, {name}", loc="left", fontsize=9, color=INK)
            ax.set_xticks([0, 6, 12, 18, 23])
            tidy(ax)
        axes[r, 0].set_ylabel("MEF (g CO₂/kWh)")
    for ax in axes[1]:
        ax.set_xlabel("hour of day (Brussels)")
    h, l = axes[0, 0].get_legend_handles_labels()
    parts = []
    for year in (2022, 2023):
        txt = ", ".join(f"{m.replace('option_a', 'option (a)').replace('pypsa_soft', 'PyPSA soft').replace('pypsa_main', 'PyPSA uncapped')} "
                        f"{s.loc[(year, m), 'spearman_hour_of_day_median_over_seasons']:.2f}"
                        for m in ("option_a", "pypsa_soft", "pypsa_main") if (year, m) in s.index)
        parts.append(f"{year}: {txt}")
    title(fig, "Which model gets the timing of the marginal emissions right?",
          "Data-based MEF = slope of the hour-to-hour change in estimated 5-zone emissions (observed generation × "
          "per-fuel rates) on the change in residual demand (demand − wind − solar − run-of-river), per season and hour. Rank agreement with the data over the 24 "
          "hours (Spearman, median of the 4 seasons): " + "; ".join(parts) + ". temp_phase3_log.md (18 Nov)", width=150)
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(out / "empirical_mef_profiles.png", dpi=200, bbox_inches="tight")
    print(f"saved {out / 'empirical_mef_profiles.png'}")


if __name__ == "__main__":
    main()

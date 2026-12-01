"""Item 6 (Julian 19 Nov): why are the PyPSA imports wrong? One-change diagnostic runs, scored together.

    python -u -m experiments.phase3_imports_diagnostics

Each variant changes ONE thing against its baseline (design and pre-registered reading:
temp_phase3_log.md, "Item 6 design", 25 Nov). Reads the saved runs in results/phase3/pypsa/
(run them first with experiments.phase3_run_pypsa; missing runs are skipped) and scores every
run of both years on:
- import:   daily import share, model vs observed (G2 test 5), and the gap in percentage points;
- flows:    BE borders with the wrong annual net direction (of 4), mean same-sign % over the 4 BE borders;
- BE gas:   % of hours the 10 BE merit units are below 100 MW (observed 1 % / 14 %), hourly NMAE %;
- CO2:      5-zone per-fuel hourly CO2 error, % of observed (cancellation ladder, fuel_hour);
- prices:   median of the 5 zone MAEs, daily load-weighted SMAPE (G2 test 3).
Writes results/phase3/imports_diagnostics.csv (one row per year x variant) and prints, per metric, the
change vs the variant's baseline and the share of the baseline's import-share gap removed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import emissions_vs_observed as ev
from price_signals import pypsa_validation as pv

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3" / "pypsa"
OUT = ROOT / "results" / "phase3" / "imports_diagnostics.csv"
BASE = "d10_floor_cost-main_pmax-cap7d_soft_link-0.99"
# name: (tag, baseline name, what changes)
VARIANTS = {
    "cap7d_soft": (BASE, None, "baseline (default)"),
    "main": ("d10_floor_cost-main_pmax-main_link-0.99", None, "baseline without the cap (for nl_other_gas)"),
    "fr_nuclear_observed": (BASE + "_frnucobs", "cap7d_soft", "H1: FR nuclear capped at observed output"),
    "link_p95": ("d10_floor_cost-main_pmax-cap7d_soft_link-0.95", "cap7d_soft", "H2: link limits p95 of observed"),
    "link_max": ("d10_floor_cost-main_pmax-cap7d_soft_link-max", "cap7d_soft", "H2: link limits = observed max"),
    "fix_be_borders": (BASE + "_fixlinks-be", "cap7d_soft", "H2: the 4 BE borders at observed flows"),
    "fix_other_borders": (BASE + "_fixlinks-other", "cap7d_soft", "H2: the 4 non-BE borders at observed flows"),
    "nl_other_gas": ("d10_floor_cost-main_pmax-nl_other_gas_link-0.99", "main", "H3: NL 'Other' counted as running gas"),
    "be_ttf": ("d10_floor_cost-be_ttf_pmax-cap7d_soft_link-0.99", "cap7d_soft", "H4: BE gas priced at TTF, not ZTP"),
    "np_box_be": (BASE + "_npbox-be", "cap7d_soft", "H5: BE net position within the flow-based min/max (JAO)"),
    "maxbex": (BASE + "_maxbex", "cap7d_soft", "H6: Core AC border limits = min(p99, hourly JAO MaxBex)"),
    "gb_decoupled": (BASE + "_fixlinks-gb", "cap7d_soft", "H7: the 3 GB links at observed flows (explicit auctions)"),
    "anchor_be_nom": (BASE + "_anchor-be_nom", "cap7d_soft",
                      "30 Nov: BE links at Elia DA nominations; +delta importable only where the border had room"),
    "anchor_be_nom_cong": (BASE + "_anchor-be_nom_cong", "cap7d_soft",
                           "30 Nov: only congested BE borders at the DA nominations (GB always), free where prices equal"),
}


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def score(year: int, tag: str, obs: tuple, inputs: tuple) -> dict:
    hourly = _read(RES / f"{year}_{tag}_hourly.csv")
    bal, da, fl = inputs
    g2 = pd.DataFrame(pv.evaluate(year, hourly, bal, da, fl)).set_index("item")
    g, c = ev.pypsa_hourly(year, tag)
    g_obs, c_obs = obs
    g, c = g.reindex(g_obs.index).fillna(0.0), c.reindex(g_obs.index).fillna(0.0)
    canc = ev.cancellation(year, (obs, {"m": (g, c)})).set_index(["zone", "level"])["error_pct_of_obs"]
    be, be_obs = g["BE|gas"], g_obs["BE|gas"]
    borders = ["BE-FR", "BE-NL", "BE-DE_LU", "BE-GB"]
    share_m = float(g2.at["daily_import_share_model", "value"])
    share_o = float(g2.at["daily_import_share_observed", "value"])
    return {
        "import_share_model_pct": share_m, "import_share_observed_pct": share_o,
        "import_share_gap_pp": abs(share_m - share_o),
        "be_borders_wrong_direction": int(sum(not g2.at[f"annual_net_twh_{b}", "pass"] for b in borders)),
        "be_borders_same_sign_mean_pct": float(np.mean([g2.at[f"sign_pct_{b}", "value"] for b in borders])),
        "be_gas_below_100mw_pct": float((be < 100).mean() * 100),
        "be_gas_below_100mw_observed_pct": float((be_obs < 100).mean() * 100),
        "be_gas_nmae_pct": float((be - be_obs).abs().mean() / be_obs.mean() * 100),
        "co2_fuel_hour_error_pct": float(canc.loc[("5 zones", "fuel_hour")]),
        "price_mae_median": float(g2.at["mae_median_5_zones", "value"]),
        "price_smape_daily": float(g2.at["smape_daily_load_weighted", "value"]),
        "shedding_h": int((hourly["shedding_mw"] > 1).sum()),
    }


def main():
    rows = []
    for year in (2022, 2023):
        d = ROOT / "data" / "pypsa_inputs" / str(year)
        inputs = (_read(d / "balance.csv"), _read(d / "da_prices_observed.csv"), _read(d / "flows_observed.csv"))
        obs = ev.observed_hourly(year)
        for name, (tag, base, what) in VARIANTS.items():
            if not (RES / f"{year}_{tag}_hourly.csv").exists():
                print(f"{year} {name}: run missing ({tag}), skipped")
                continue
            rows.append({"year": year, "variant": name, "baseline": base or "", "change": what,
                         **score(year, tag, obs, inputs)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, float_format="%.4g")
    metrics = ["import_share_gap_pp", "be_borders_wrong_direction", "be_borders_same_sign_mean_pct",
               "be_gas_below_100mw_pct", "be_gas_nmae_pct", "co2_fuel_hour_error_pct", "price_mae_median",
               "price_smape_daily", "shedding_h"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\nvalues per variant and year:")
        print(df.set_index(["variant", "year"])[metrics].round(1).to_string())
        print("\nchange vs baseline (negative = closer to observed for gaps/errors; same-sign %: positive = better):")
        idx = df.set_index(["variant", "year"])
        out = []
        for (name, year), r in idx.iterrows():
            base = VARIANTS[name][1]
            if not base or (base, year) not in idx.index:
                continue
            b = idx.loc[(base, year)]
            d = {m: r[m] - b[m] for m in metrics}
            d["import_gap_removed_pct"] = 100 * (b["import_share_gap_pp"] - r["import_share_gap_pp"]) / b["import_share_gap_pp"]
            out.append({"variant": name, "year": year, **d})
        if out:
            print(pd.DataFrame(out).set_index(["variant", "year"]).round(1).to_string())
    print(f"\nsaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

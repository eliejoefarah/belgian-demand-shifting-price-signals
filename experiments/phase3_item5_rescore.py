"""Item 5 re-scored on the scoring MEF (30 Nov, plan A2; temp_phase3_log.md "A2: re-score item 5").

    python -u -m experiments.phase3_item5_rescore

Every day-ahead signal of item 5 / Phase 5 H-A scored on the same hours against three backcast references:
cong = the scoring MEF (pypsa_model.SCORING_TAG), soft = the cap7d_soft backcast used until 30 Nov, be_nom = the
diagnostic anchored run. Metric: k=4 / k=8 captured % (phase5_quick_hypotheses.capture, per Brussels day).
Signals: persistence 2 d / 7 d of each reference, PyPSA day-ahead (cap7d_soft _fc, Delta 10 and 500), option (a) via
model, coupling-aware day-ahead (tau 1, partial -> PyPSA), DA price, ensemble mean (20), price-implied nearest / soft
(sigma 10, as designed), price + lambda x ensemble (lambda 85 and 500 EUR/t), AEF and Chronos-2 gas share; plan A3
(when run): anchored day-ahead point forecast and anchored ensemble mean.
Pass rule (item 5, 26 Nov): k=4 >= best persistence + 20 points, both years.
Writes results/phase3/item5_rescore.csv.
"""
import warnings
from pathlib import Path

import pandas as pd

from experiments.phase3_coupling_aware_mef import combine, load_year
from experiments.phase3_item5_ensemble import ensemble
from experiments.phase5_quick_hypotheses import aef, capture, chronos, da_prices, ensemble_mean, option_a_via
from price_signals import pypsa_model as pm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3" / "item5_rescore.csv"
REFS = {"cong": pm.SCORING_TAG, "soft": pm.SOFT_TAG, "be_nom": pm.ROBUSTNESS_TAGS["be_nom"]}


def signals(year: int) -> dict[str, pd.Series]:
    ca = load_year(year)
    price = da_prices(year)["BE"]
    ens = ensemble_mean(year)
    pi = pd.read_csv(ROOT / "results" / "phase3" / f"price_implied_mef_{year}_hourly.csv", index_col=0)
    pi.index = pd.to_datetime(pi.index, utc=True)
    s = {"PyPSA day-ahead (Δ10)": pm.load_mef(year, pm.SOFT_TAG + "_fc"),
         "PyPSA day-ahead (Δ500)": pm.load_mef(year, pm.SOFT_TAG.replace("d10", "d500", 1) + "_fc"),
         "option (a) via model": option_a_via(),
         "coupling-aware day-ahead": combine(ca, 1.0, "pypsa", "a_via", "p_fc"),
         "DA price": price,
         "ensemble mean (20)": ens,
         "price-implied nearest": pi["price_nearest"],
         "price-implied soft (σ 10)": pi["price_soft"],
         "price + 85 €/t × ensemble": price + 85 * ens / 1000,
         "price + 500 €/t × ensemble": price + 500 * ens / 1000,
         "AEF (perfect info)": aef(year),
         "Chronos-2 gas share": chronos("gas_share")}
    # plan A3 (if run): day-ahead model anchored like the scoring MEF on the 12:57 market result
    s["PyPSA day-ahead anchored (Δ10)"] = pm.load_mef(year, pm.SOFT_TAG + "_fc_anchor-be_nom_cong_dam")
    s["PyPSA day-ahead anchored, GB free (Δ10)"] = pm.load_mef(year, pm.SOFT_TAG + "_fc_anchor-be_nom_cong_dam-gbfree")
    ea = ensemble(year, 20, anchored=True)
    s["ensemble mean anchored (20)"] = ea["mean"] if ea else None
    return {k: v for k, v in s.items() if v is not None}


def main():
    warnings.filterwarnings("ignore")
    rows = []
    for year in (2022, 2023):
        refs = {r: pm.load_mef(year, t) for r, t in REFS.items()}
        sig = signals(year)
        common = pd.concat({**{f"ref_{r}": m for r, m in refs.items()}, **sig}, axis=1).dropna().index
        common = common[common.isin(common - pd.Timedelta(hours=168))]       # persistence 7 d defined too
        for r, ref in refs.items():
            s_all = {**sig, "persistence 2 d": ref.shift(48, freq="h"), "persistence 7 d": ref.shift(168, freq="h")}
            a = ref.reindex(common)
            for n, s in s_all.items():
                s = s.reindex(common)
                rows.append({"year": year, "ref": r, "signal": n, "hours": int(s.notna().sum()),
                             "k4": capture(a, s, 4), "k8": capture(a, s, 8)})
        print(f"{year}: {len(common)} common hours", flush=True)
    df = pd.DataFrame(rows)
    best = (df[df.signal.str.startswith("persistence")].groupby(["year", "ref"])["k4"].max()
            .rename("best_persistence_k4"))
    df = df.merge(best.reset_index(), on=["year", "ref"])
    df["gap_k4"] = df["k4"] - df["best_persistence_k4"]
    df.to_csv(OUT, index=False, float_format="%.4g")
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(df.pivot_table(index="signal", columns=["ref", "year"], values="k4").round(1)
              [["cong", "soft", "be_nom"]].to_string())
        g = df[df.ref == "cong"].pivot_table(index="signal", columns="year", values="gap_k4")
        print("\npass rule on the scoring MEF (gap >= 20 both years):", list(g[(g >= 20).all(axis=1)].index))
    print(f"saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

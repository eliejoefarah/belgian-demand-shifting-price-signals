"""Plan A3 check (30 Nov): the day-ahead market result vs Elia's nominations as the BE-link anchor.

    python -u -m experiments.phase3_dayahead_anchor_check

Per BE border and for the BE total, hourly, + = BE export: ENTSO-E day-ahead scheduled exchanges (SDAC result, 12:57
D-1; pypsa_model.load_be_anchor(source="dayahead_market")) vs Elia ods020 nominations (14:30 D-1, the scoring
backcast's anchor) and vs the physical flows (Elia ods026): Pearson r, MAE, annual net TWh, hours without a value.
Writes results/phase3/dayahead_anchor_check.csv.
"""
import pandas as pd

from experiments.phase3_be_imports_check import physical
from price_signals import pypsa_model as pm


def main():
    rows = []
    for y in (2022, 2023):
        idx = pm.load_inputs(y, "main", "cap7d_soft", 0.99)["demand"].index
        dam = pm.load_be_anchor(y, idx, source="dayahead_market")["flow"]
        nom = pm.load_be_anchor(y, idx, source="ods020")["flow"]
        ph = physical(y).resample("h").mean().reindex(idx)
        ph = pd.DataFrame({f"BE-{z}": ph[z] for z in ("FR", "NL", "DE_LU", "GB")})
        cols = list(pm.BE_LINKS) + ["BE total"]
        for d in (dam, nom, ph):
            d["BE total"] = d[list(pm.BE_LINKS)].sum(axis=1, min_count=4)
        for c in cols:
            for name, ref in (("vs ods020 nominations", nom), ("vs physical", ph)):
                m = dam[c].notna() & ref[c].notna()
                rows.append({"year": y, "border": c, "comparison": name, "hours": int(m.sum()),
                             "missing_market_h": int(dam[c].isna().sum()), "r": dam.loc[m, c].corr(ref.loc[m, c]),
                             "mae_mw": (dam.loc[m, c] - ref.loc[m, c]).abs().mean(),
                             "market_net_twh": dam.loc[m, c].sum() / 1e6, "ref_net_twh": ref.loc[m, c].sum() / 1e6})
    df = pd.DataFrame(rows)
    df.to_csv(pm.ROOT / "results" / "phase3" / "dayahead_anchor_check.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200):
        print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

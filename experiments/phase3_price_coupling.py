"""Item 6, non-circular check: does the model put Belgium on the right side of its neighbours' prices?

    python -u -m experiments.phase3_price_coupling

Trade in the model follows price differences between zones. Using only day-ahead prices (observed: ENTSO-E /
Elexon in data/pypsa_inputs/{year}/da_prices_observed.csv; model: price_<zone> of the saved PyPSA runs), no flows
imposed, per Belgian border X in FR, NL, DE_LU, GB and per year:
- coupled_pct: share of hours with |p_BE - p_X| <= TOL (border not congested; for GB, not market-coupled since
  2021, so only indicative);
- sign_agree_pct: among hours where the observed spread |p_BE - p_X| > SIG, share where the model's spread has the
  same sign (BE cheaper / dearer than X in both);
- mean spread (p_BE - p_X), observed and model, EUR/MWh.
Hours with load shedding or soft-cap (above-cap) use in the model are excluded (scarcity prices). Writes
results/phase3/price_coupling.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3" / "pypsa"
OUT = ROOT / "results" / "phase3" / "price_coupling.csv"
TOL = 0.5          # EUR/MWh: equal prices (model noise is 0.009-0.011)
SIG = 1.0          # EUR/MWh: observed spread large enough to have a sign
VARIANTS = {"cap7d_soft": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99",
            "cap7d_soft_uc_be": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99_uc-be",
            "main": "d10_floor_cost-main_pmax-main_link-0.99",
            "maxbex": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99_maxbex",
            "gb_decoupled": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99_fixlinks-gb"}
NEIGHBOURS = ("FR", "NL", "DE_LU", "GB")


def _read(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def main():
    rows = []
    for year in (2022, 2023):
        obs = _read(ROOT / "data" / "pypsa_inputs" / str(year) / "da_prices_observed.csv")
        for name, tag in VARIANTS.items():
            f = RES / f"{year}_{tag}_hourly.csv"
            if not f.exists():
                continue
            h = _read(f)
            ok = (h["shedding_mw"] <= 1) & (h.get("above_cap_mw", 0) <= 1)
            for x in NEIGHBOURS:
                so = (obs["BE"] - obs[x]).reindex(h.index)
                sm = h["price_BE"] - h[f"price_{x}"]
                m = ok & so.notna()
                big = m & (so.abs() > SIG)
                rows.append({
                    "year": year, "variant": name, "border": f"BE-{x}", "hours": int(m.sum()),
                    "coupled_obs_pct": 100 * float((so[m].abs() <= TOL).mean()),
                    "coupled_model_pct": 100 * float((sm[m].abs() <= TOL).mean()),
                    "sign_agree_pct": 100 * float((np.sign(sm[big]) == np.sign(so[big])).mean()),
                    "be_cheaper_obs_pct": 100 * float((so[big] < 0).mean()),
                    "be_cheaper_model_pct": 100 * float((sm[big] < 0).mean()),
                    "mean_spread_obs": float(so[m].mean()), "mean_spread_model": float(sm[m].mean()),
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, float_format="%.4g")
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(df.set_index(["variant", "year", "border"]).round(1).to_string())
    print(f"\nsaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

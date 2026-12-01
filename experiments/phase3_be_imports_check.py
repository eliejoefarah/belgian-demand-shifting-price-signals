"""Julian 30 Nov, points 1 and 2: Belgian imports from Elia Open Data.

    python -u -m experiments.phase3_be_imports_check

1. Limit over the years: Belgian net import (sum of physical flows on all borders, ods026, 15-min, + = import)
   per year 2015-2025: annual net, hourly max / p99.9 / p99, hours above 4 and 5 GW, max import per border.
2. Agreement of the day-ahead nominated exchanges (ods020, known after the day-ahead coupling, ~13:00 D-1) with
   the physical flows, per border and for the Belgian total, hourly, 2022-23, with the PyPSA cap7d_soft flows as the
   benchmark: Pearson r, same-sign share, MAE, annual net (+ = BE export).
Inputs: data/elia_physical_flow_{year}.csv, data/elia_nominations_dayahead_{year}.csv (scripts/download_elia.py),
results/phase3/pypsa/{year}_{BASE}_hourly.csv.
Writes results/phase3/be_import_limit_by_year.csv and results/phase3/be_schedule_agreement.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3"
BASE = "d10_floor_cost-main_pmax-cap7d_soft_link-0.99"
ZONE = {"France": "FR", "Netherlands": "NL", "Germany": "DE_LU", "Luxembourg": "LU", "UnitedKingdom": "GB"}
BORDERS = ("FR", "NL", "DE_LU", "GB")


def physical(year: int) -> pd.DataFrame:
    """15-min physical flow per border, MW, + = export from Belgium; Luxembourg added to DE_LU (model zone)."""
    d = pd.read_csv(ROOT / "data" / f"elia_physical_flow_{year}.csv", encoding="utf-8-sig")
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
    w = d.pivot_table(index="datetime", columns="controlarea", values="physicalflowatborder", aggfunc="sum")
    w = w.rename(columns=ZONE)
    if "LU" in w:
        w["DE_LU"] = w.get("DE_LU", 0) + w.pop("LU")
    return w


def nominations(year: int) -> pd.DataFrame:
    """15-min day-ahead nominated net exchange per border, MW, + = export from Belgium."""
    n = pd.read_csv(ROOT / "data" / f"elia_nominations_dayahead_{year}.csv", encoding="utf-8-sig")
    n["datetime"] = pd.to_datetime(n["datetime"], utc=True)
    n["net"] = n["export_value"].fillna(0) - n["import_value"].fillna(0)
    return n.pivot_table(index="datetime", columns="country", values="net", aggfunc="sum").rename(columns=ZONE)


def limit_by_year(years=range(2015, 2026)) -> pd.DataFrame:
    rows = []
    for y in years:
        w = physical(y)
        net_imp = -w.sum(axis=1)
        h = net_imp.resample("h").mean()
        rows.append({"year": y, "net_import_twh": h.sum() / 1e6, "max_h_mw": h.max(), "p999_h_mw": h.quantile(0.999),
                     "p99_h_mw": h.quantile(0.99), "hours_above_4gw": int((h > 4000).sum()),
                     "hours_above_5gw": int((h > 5000).sum()), "max_net_export_h_mw": -h.min(),
                     **{f"max_import_15min_{z}": -w[z].min() for z in w.columns}})
    return pd.DataFrame(rows)


def agreement(years=(2022, 2023)) -> pd.DataFrame:
    rows = []
    for y in years:
        ph, nm = physical(y).resample("h").mean(), nominations(y).resample("h").mean()
        m = pd.read_csv(RES / "pypsa" / f"{y}_{BASE}_hourly.csv", index_col=0)
        m.index = pd.to_datetime(m.index, utc=True)
        idx = ph.index.intersection(nm.index).intersection(m.index)
        s = {z: (ph.loc[idx, z], nm.loc[idx, z].fillna(0), m.loc[idx, f"flow_BE-{z}"]) for z in BORDERS}
        s["BE total"] = tuple(sum(v[i] for v in s.values()) for i in range(3))
        for z, (p, nom, mod) in s.items():
            for name, a in (("DA nomination", nom), ("PyPSA cap7d_soft", mod)):
                rows.append({"year": y, "border": z, "series": name, "r": a.corr(p),
                             "same_sign_pct": 100 * (np.sign(a) == np.sign(p)).mean(), "mae_mw": (a - p).abs().mean(),
                             "net_twh": a.sum() / 1e6, "physical_net_twh": p.sum() / 1e6, "hours": len(idx)})
        q = physical(y).index.intersection(nominations(y).index)
        pt, nt = physical(y).loc[q, list(BORDERS)].sum(axis=1), nominations(y).loc[q, list(BORDERS)].sum(axis=1)
        rows.append({"year": y, "border": "BE total (15-min)", "series": "DA nomination", "r": nt.corr(pt),
                     "same_sign_pct": 100 * (np.sign(nt) == np.sign(pt)).mean(), "mae_mw": (nt - pt).abs().mean(),
                     "net_twh": nt.sum() / 4e6, "physical_net_twh": pt.sum() / 4e6, "hours": len(q) / 4})
    return pd.DataFrame(rows)


def main():
    lim, agr = limit_by_year(), agreement()
    lim.to_csv(RES / "be_import_limit_by_year.csv", index=False, float_format="%.4g")
    agr.to_csv(RES / "be_schedule_agreement.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(lim.round(1).to_string(index=False))
        print(agr.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

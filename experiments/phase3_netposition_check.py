"""Check 2 (25 Nov, literature report): is part of the BE flow error a yardstick artefact?

    python -u -m experiments.phase3_netposition_check

A day-ahead model reproduces the day-ahead market outcome; under flow-based coupling only net positions are
economic outcomes (Schaefer et al. 2025), while ENTSO-E physical flows (12.1.G, our current yardstick) also hold
intraday trade, balancing and loop flows. Scope: continental BE (BE-FR, BE-NL, BE-DE_LU = SDAC; Nemo/GB has
explicit auctions and is left out). Per year and saved run, the model's BE continental net export (sum of
flow_BE-X, + = export) is compared with
  (a) the observed physical continental net export (flows_observed.csv, 12.1.G), and
  (b) the ENTSO-E day-ahead net position (data/entsoe_be_{year}_net_position_dayahead.csv; SDAC, without Nemo:
      checked 25 Nov, it tracks (a) within 244/303 MW MAE, while Elia's implicit NP tracks (a) + GB).
Row "observed" = (b) scored against (a): the floor set by the yardstick difference itself.
Metrics: MAE (MW), sign agreement (% of hours where both |x| > 100 MW), mean (MW).
Pre-registered reading (temp_phase3_log.md, checks 1-4): if the model's error vs (b) is >= 50 % smaller than vs (a)
in both years, switch the yardstick; else (a) stands. Writes results/phase3/netposition_check.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3" / "pypsa"
OUT = ROOT / "results" / "phase3" / "netposition_check.csv"
BASE = "d10_floor_cost-main_pmax-cap7d_soft_link-0.99"
VARIANTS = {"cap7d_soft": BASE, "main": "d10_floor_cost-main_pmax-main_link-0.99",
            "cap7d_soft_uc_be": BASE + "_uc-be", "maxbex": BASE + "_maxbex", "gb_decoupled": BASE + "_fixlinks-gb"}
CONT = ("FR", "NL", "DE_LU")
SIGN_MIN = 100.0


def _read(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def compare(x: pd.Series, ref: pd.Series) -> dict:
    m = x.notna() & ref.notna()
    x, ref = x[m], ref[m]
    big = (x.abs() > SIGN_MIN) & (ref.abs() > SIGN_MIN)
    return {"hours": int(m.sum()), "mae_mw": float((x - ref).abs().mean()),
            "sign_agree_pct": float((np.sign(x[big]) == np.sign(ref[big])).mean() * 100),
            "mean_mw": float(x.mean()), "ref_mean_mw": float(ref.mean())}


def observed(year: int) -> tuple[pd.Series, pd.Series]:
    f = _read(ROOT / "data" / "pypsa_inputs" / str(year) / "flows_observed.csv")
    phys = sum(f[f"BE->{x}"] - f[f"{x}->BE"] for x in CONT)
    npos = _read(ROOT / "data" / f"entsoe_be_{year}_net_position_dayahead.csv").iloc[:, 0]
    return phys, npos.reindex(phys.index)


def main():
    rows = []
    for year in (2022, 2023):
        phys, npos = observed(year)
        rows.append({"year": year, "variant": "observed (b vs a)", "yardstick": "physical", **compare(npos, phys)})
        for name, tag in VARIANTS.items():
            f = RES / f"{year}_{tag}_hourly.csv"
            if not f.exists():
                print(f"{year} {name}: run missing, skipped")
                continue
            h = _read(f)
            model = sum(h[f"flow_BE-{x}"] for x in CONT)
            for yard, ref in (("physical", phys), ("dayahead_np", npos)):
                rows.append({"year": year, "variant": name, "yardstick": yard, **compare(model, ref.reindex(model.index))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, float_format="%.4g")
    with pd.option_context("display.width", 200):
        print(df.set_index(["year", "variant", "yardstick"]).round(1).to_string())
        w = df[df.variant != "observed (b vs a)"].pivot_table(index=["year", "variant"], columns="yardstick",
                                                               values="mae_mw")
        w["mae_reduction_pct"] = 100 * (w["physical"] - w["dayahead_np"]) / w["physical"]
        print("\nMAE vs physical and vs day-ahead NP (reduction >= 50 % in both years = switch yardstick):")
        print(w.round(1).to_string())
    print(f"\nsaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

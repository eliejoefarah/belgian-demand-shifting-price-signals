"""Item 5, step 1 (25 Nov): who meets a change in Belgian load, PyPSA vs observed, and the MEF bias it implies.

    python -u -m experiments.phase3_item5_response_check

Pre-registered in temp_phase3_log.md ("Item 5 ... Step 1"). Same estimator on both sides:
response_shares.slope_shares (OLS through the origin of each category's change on the change of BE residual
load = load - wind - solar; hourly changes and day-to-day changes of daily means), same observed residual.
Observed categories: response_shares.hourly_balance. Model (saved runs in results/phase3/pypsa/):
  10 CCGTs     = sum of the BE merit-unit generators (incl. above-cap) in the dispatch parquet;
  net imports  = boundary net import - sum of flow_BE-X (as pypsa_validation);
  curtailment  = curtailed_mw_BE, entered as a negative supply;
the other categories are fixed at observed in the model, so they carry their observed shares.
s = CCGT / (CCGT + net imports): share of the endogenous part met by the BE CCGTs.
MEF bias indicator: the model MEF split into its BE part (d_co2_t_BE) and foreign part; mean emission rate of
each per MWh responded; MEF_alt = s_obs * ef_BE + (1 - s_obs) * ef_foreign vs the model's mean MEF.
Writes results/phase3/item5_response_check.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import response_shares as rs

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3" / "pypsa"
OUT = ROOT / "results" / "phase3" / "item5_response_check.csv"
DELTA = 10.0                                            # MW of the MEF perturbation (d10 runs)
VARIANTS = {"cap7d_soft": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99",
            "main": "d10_floor_cost-main_pmax-main_link-0.99",
            "cap7d_soft_uc_be": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99_uc-be",
            "cap7d_soft_anchor_be_nom": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99_anchor-be_nom",
            "cap7d_soft_anchor_be_nom_cong": "d10_floor_cost-main_pmax-cap7d_soft_link-0.99_anchor-be_nom_cong"}
ZONES = ("BE", "FR", "NL", "DE_LU", "GB")
BE_BORDERS = ("FR", "NL", "DE_LU", "GB")


def _read(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def daily(s):
    return s.tz_convert("Europe/Brussels").resample("1D").mean()


def shares(cats: pd.DataFrame, residual: pd.Series) -> dict:
    out = {}
    for lab, c, r in (("hourly", cats.diff(), residual.diff()), ("daily", daily(cats).diff(), daily(residual).diff())):
        sh = rs.slope_shares(c, r)
        for k, v in sh.items():
            out[f"{k}_{lab}_pct"] = float(v)
        out[f"s_ccgt_{lab}"] = float(sh["ccgt"] / (sh["ccgt"] + sh["net_imports"]))
    return out


def observed(year: int) -> tuple[dict, pd.Series]:
    h, merit = rs.hourly_balance(year)
    residual = h["LOAD"] - h["Wind"] - h["Solar"]
    cats = pd.DataFrame({"ccgt": h[merit].sum(axis=1), "net_imports": h["Net imports"]})
    return shares(cats, residual), residual


def model(year: int, tag: str, residual: pd.Series) -> dict:
    h = _read(RES / f"{year}_{tag}_hourly.csv")
    d = pd.read_parquet(RES / f"{year}_{tag}_dispatch.parquet")
    d.index = pd.to_datetime(d.index, utc=True)
    bal = _read(ROOT / "data" / "pypsa_inputs" / str(year) / "balance.csv")
    ccgt = d[[c for c in d.columns if str(c).startswith("BE|gas|unit|")]].sum(axis=1)
    imp = bal["BE|boundary_net_import"].reindex(h.index) - sum(h[f"flow_BE-{x}"] for x in BE_BORDERS)
    cats = pd.DataFrame({"ccgt": ccgt.reindex(h.index), "net_imports": imp, "curtailment": -h["curtailed_mw_BE"]})
    out = shares(cats, residual.reindex(h.index))
    # marginal response (+10 MW perturbation) and the MEF split, hours with a valid MEF
    ok = h["mef_g_per_kwh"].notna()
    r_be = h.loc[ok, "resp_BE_gas"]
    resp_cols = [c for c in h.columns if c.startswith("resp_") and not c.startswith("resp_BE_")]
    r_for = h.loc[ok, resp_cols].sum(axis=1)
    co2_be = h.loc[ok, "d_co2_t_BE"]
    co2_for = sum(h.loc[ok, f"d_co2_t_{z}"] for z in ZONES if z != "BE")
    ef_be = float(co2_be.sum() / (r_be.sum() * DELTA)) * 1000           # g/kWh per MWh met by BE gas
    ef_for = float(co2_for.sum() / (r_for.sum() * DELTA)) * 1000        # g/kWh per MWh met abroad
    out.update({"s_marginal": float(r_be.mean()), "resp_foreign_mean": float(r_for.mean()),
                "ef_be_g_per_kwh": ef_be, "ef_foreign_g_per_kwh": ef_for,
                "mef_mean": float(h.loc[ok, "mef_g_per_kwh"].mean()),
                "mef_be_part": float((co2_be / DELTA * 1000).mean()),
                "mef_foreign_part": float((co2_for / DELTA * 1000).mean()),
                "hours_be_gas_marginal_pct": float((r_be > 0.5).mean() * 100)})
    return out


def main():
    rows = []
    for year in (2022, 2023):
        obs, residual = observed(year)
        rows.append({"year": year, "variant": "observed", **obs})
        for name, tag in VARIANTS.items():
            if not (RES / f"{year}_{tag}_hourly.csv").exists():
                print(f"{year} {name}: run missing, skipped")
                continue
            m = model(year, tag, residual)
            for lab in ("hourly", "daily"):
                s_obs = obs[f"s_ccgt_{lab}"]
                m[f"mef_alt_{lab}"] = s_obs * m["ef_be_g_per_kwh"] + (1 - s_obs) * m["ef_foreign_g_per_kwh"]
                m[f"mef_bias_{lab}_pct"] = 100 * (m["mef_mean"] - m[f"mef_alt_{lab}"]) / m[f"mef_alt_{lab}"]
            rows.append({"year": year, "variant": name, **m})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, float_format="%.4g")
    cols = ["ccgt_hourly_pct", "net_imports_hourly_pct", "s_ccgt_hourly", "ccgt_daily_pct", "net_imports_daily_pct",
            "s_ccgt_daily", "s_marginal", "hours_be_gas_marginal_pct", "ef_be_g_per_kwh", "ef_foreign_g_per_kwh",
            "mef_mean", "mef_be_part", "mef_foreign_part", "mef_alt_hourly", "mef_alt_daily",
            "mef_bias_hourly_pct", "mef_bias_daily_pct"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.set_index(["year", "variant"])[[c for c in cols if c in df]].T.round(2).to_string())
    print(f"\nsaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

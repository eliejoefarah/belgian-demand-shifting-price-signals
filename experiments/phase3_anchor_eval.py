"""Anchored-BE-flows PyPSA variant vs cap7d_soft (30 Nov; design and pre-fixed reading: temp_phase3_log.md,
"Anchored-BE-flows PyPSA variant").

    python -u -m experiments.phase3_anchor_eval

1. Price consistency (the decisive, non-circular test): MAE |implied marginal cost - observed BE DA price|, all hours
   and BE price-separated hours. Implied cost: anchored = mc_response_eur_per_mwh (cost of serving the extra BE MWh),
   cap7d_soft = price_BE (its BE nodal price = the same quantity with free links), option (a) = the cost of its
   marginal BE unit (as experiments.phase3_coupling_aware_mef). Common hours only (all three defined, no slack).
2. MEF: NaN hours (slack responds), mean, share of the extra MWh met by BE units, hourly Pearson and within-day
   Spearman with the cap7d_soft MEF, and the k=4 capture of each MEF scored on the other (how much the choice of
   scoring MEF changes which hours count as clean).
The BE-gas, G2 and CO2 metrics come from experiments.phase3_imports_diagnostics (variant anchor_be_nom) and the
response shares from experiments.phase3_item5_response_check (variant cap7d_soft_anchor_be_nom).
Both anchored variants (pypsa_model.ANCHORS: be_nom, be_nom_cong = the scoring MEF since 30 Nov) are evaluated;
model names anchor_<variant>. Writes results/phase3/anchor_eval.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.phase3_coupling_aware_mef import load_year
from price_signals.pypsa_model import ANCHORS
from visualization_scripts.phase4_hour_picking import captured

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3"
BASE = "d10_floor_cost-main_pmax-cap7d_soft_link-0.99"
BRU = "Europe/Brussels"


def _read(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def _capture(actual: pd.Series, signal: pd.Series, k: int = 4) -> float:
    d = pd.DataFrame({"actual": actual, "q0.5": signal}).dropna()
    day = d.index.tz_convert(BRU).tz_localize(None).normalize()
    long = pd.DataFrame({"target": "mef", "variant": "x", "timestamp": d.index, "day": day,
                         "actual": d["actual"].to_numpy(), "q0.5": d["q0.5"].to_numpy()})
    return float(captured(long, k)[0]["captured_pct"].iloc[0])


def evaluate(year: int, anchor: str) -> list[dict]:
    ca = load_year(year)                                   # p_obs, a_cost, p_price, p_ok, regime_1.0
    base = _read(RES / "pypsa" / f"{year}_{BASE}_hourly.csv")
    anch = _read(RES / "pypsa" / f"{year}_{BASE}_anchor-{anchor}_hourly.csv")
    name = f"anchor_{anchor}"
    idx = ca.index.intersection(anch.index)
    c = ca.loc[idx]
    imp = pd.DataFrame({"option_a": c["a_cost"], "cap7d_soft": c["p_price"].where(c["p_ok"]),
                        name: anch.loc[idx, "mc_response_eur_per_mwh"]})
    ok = c["p_obs"].notna() & imp.notna().all(axis=1)
    rows = []
    for reg in ("all", "separated", "coupled_any"):
        m = ok if reg == "all" else ok & ((c["regime_1.0"] == "separated") if reg == "separated"
                                          else (c["regime_1.0"] != "separated"))
        for k in imp:
            rows.append({"year": year, "test": "price_consistency", "subset": reg, "model": k,
                         "value": float((imp.loc[m, k] - c.loc[m, "p_obs"]).abs().mean()), "hours": int(m.sum())})
    mb, ma = base["mef_g_per_kwh"], anch["mef_g_per_kwh"].reindex(base.index)
    be_resp = lambda h: h[[x for x in h if x.startswith("resp_BE_")]].sum(axis=1)
    both = mb.notna() & ma.notna()
    day = mb.index.tz_convert(BRU).tz_localize(None).normalize()
    sp = pd.DataFrame({"a": ma, "b": mb})[both].groupby(day[both]).apply(
        lambda g: g["a"].corr(g["b"], method="spearman")).mean()
    for k, h in (("cap7d_soft", base), (name, anch)):
        mef = h["mef_g_per_kwh"]
        rows += [{"year": year, "test": "mef", "subset": "all", "model": k, "value": v, "hours": len(h), "metric": n}
                 for n, v in (("nan_hours_pct", 100 * mef.isna().mean()), ("mean_g_per_kwh", mef.mean()),
                              ("share_extra_mwh_met_by_be_pct", 100 * be_resp(h)[mef.notna()].mean()),
                              ("shedding_hours", int((h["shedding_mw"] > 1).sum())))]
    rows += [{"year": year, "test": "mef_agreement", "subset": "all", "model": f"{name} vs cap7d_soft",
              "metric": n, "value": v, "hours": int(both.sum())}
             for n, v in (("pearson_hourly", float(ma[both].corr(mb[both]))), ("within_day_spearman", float(sp)),
                          ("k4_capture_anchor_signal_scored_on_cap7d_soft", _capture(mb, ma)),
                          ("k4_capture_cap7d_soft_signal_scored_on_anchor", _capture(ma, mb)))]
    return rows


def main():
    rows = []
    for anchor in ANCHORS:
        for year in (2022, 2023):
            if not (RES / "pypsa" / f"{year}_{BASE}_anchor-{anchor}_hourly.csv").exists():
                print(f"{year} {anchor}: anchored run missing, skipped")
                continue
            rows += evaluate(year, anchor)
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=[c for c in ("year", "test", "subset", "model", "metric") if c in df], keep="first")
    df.to_csv(RES / "anchor_eval.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200):
        pc = df[df.test == "price_consistency"].pivot_table(index=["subset", "model"], columns="year", values="value")
        print("price consistency, MAE |implied cost - observed BE price| (EUR/MWh):\n", pc.round(1))
        rest = df[df.test != "price_consistency"].pivot_table(index=["test", "metric", "model"], columns="year",
                                                               values="value")
        print("\nMEF:\n", rest.round(2))


if __name__ == "__main__":
    main()

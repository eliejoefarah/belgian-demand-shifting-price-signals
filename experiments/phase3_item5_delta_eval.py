"""Fleet-scale MEF (25 Nov): does a larger perturbation make the PyPSA MEF smoother and predictable day-ahead?

    python -u -m experiments.phase3_item5_delta_eval [--anchor be_nom_cong]

Pre-registered in temp_phase3_log.md, "Fleet-scale MEF". For each perturbation size Delta in (10, 100, 500) MW and
year, from the saved runs (backcast d{Delta} and forecast d{Delta}_fc; missing runs are skipped):
- smoothness of the backcast MEF: share of hours <= 50 or >= 900 g/kWh, lag-1 autocorrelation, mean within-day
  standard deviation, NaN hours (slack responds);
- predictability: forecast MEF vs backcast MEF at the same Delta (Phase 4 `captured`, k = 4 / 8, within-day
  Spearman), vs persistence of the backcast (2 d / 7 d);
- the option (a) via-model signal (Phase 4) scored on the PyPSA backcast at that Delta.
--anchor be_nom_cong (30 Nov, plan A4): the backcast at each Delta is the scoring model (runs
`phase3_run_pypsa YEAR --delta D --anchor be_nom_cong`); the day-ahead signal stays the cap7d_soft forecast run at the
same Delta. Writes results/phase3/item5_delta_eval.csv (or item5_delta_eval_anchor-be_nom_cong.csv).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from visualization_scripts.phase4_hour_picking import captured

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3" / "pypsa"
OUT = ROOT / "results" / "phase3" / "item5_delta_eval.csv"
DELTAS = (10, 100, 500)
REST = "_floor_cost-main_pmax-cap7d_soft_link-0.99"
BRU = "Europe/Brussels"


def _mef(year: int, tag: str) -> pd.Series | None:
    f = RES / f"{year}_{tag}_hourly.csv"
    if not f.exists():
        return None
    h = pd.read_csv(f, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True)
    return h["mef_g_per_kwh"]


def score(ref: pd.Series, signals: dict) -> list[dict]:
    d = pd.DataFrame({"actual": ref, **signals}).dropna()
    day = d.index.tz_convert(BRU).tz_localize(None).normalize()
    rows = []
    for v in signals:
        long = pd.DataFrame({"target": "mef", "variant": v, "timestamp": d.index, "day": day,
                             "actual": d["actual"].to_numpy(), "q0.5": d[v].to_numpy()})
        rows.append({"signal": v, "hours": len(d),
                     "captured_k4_pct": captured(long, 4)[0]["captured_pct"].iloc[0],
                     "captured_k8_pct": captured(long, 8)[0]["captured_pct"].iloc[0],
                     "within_day_spearman": d.groupby(day).apply(lambda g: g[v].corr(g["actual"], method="spearman")).mean()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", choices=("be_nom_cong",), default=None)
    a = ap.parse_args()
    anc = f"_anchor-{a.anchor}" if a.anchor else ""
    out_file = OUT.with_name(OUT.stem + anc + OUT.suffix)
    via = pd.read_parquet(ROOT / "results" / "phase4" / "mef_via_model_hourly.parquet")
    via.index = pd.to_datetime(via.index, utc=True)
    rows = []
    for year in (2022, 2023):
        for delta in DELTAS:
            tag = f"d{delta}{REST}"
            ref = _mef(year, tag + anc)
            if ref is None:
                print(f"{year} d{delta}: backcast run missing, skipped")
                continue
            day = ref.index.tz_convert(BRU).tz_localize(None).normalize()
            smooth = {"year": year, "delta_mw": delta, "mef_mean": ref.mean(), "nan_h": int(ref.isna().sum()),
                      "extreme_pct": 100 * float(((ref <= 50) | (ref >= 900))[ref.notna()].mean()),
                      "lag1_autocorr": ref.autocorr(1), "within_day_std": ref.groupby(day).std().mean()}
            sig = {"persist_2d": ref.shift(48, freq="h").reindex(ref.index),
                   "persist_7d": ref.shift(168, freq="h").reindex(ref.index),
                   "option_a_via": via["via_model"].reindex(ref.index)}
            fc = _mef(year, tag + "_fc")
            if fc is None:
                print(f"{year} d{delta}: forecast run missing, scored without it")
            else:
                sig["pypsa_fc"] = fc.reindex(ref.index)
            for r in score(ref, sig):
                rows.append({**smooth, **r})
    out = pd.DataFrame(rows)
    out.to_csv(out_file, index=False, float_format="%.4g")
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(out.drop_duplicates(["year", "delta_mw"])[["year", "delta_mw", "mef_mean", "nan_h", "extreme_pct",
                                                         "lag1_autocorr", "within_day_std"]].round(2).to_string(index=False))
        print()
        print(out.set_index(["year", "delta_mw", "signal"])[["hours", "captured_k4_pct", "captured_k8_pct",
                                                             "within_day_spearman"]].round(2).to_string())
    print(f"\nsaved {out_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

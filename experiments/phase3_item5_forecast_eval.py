"""Item 5, step 2 evaluation: how good is the day-ahead PyPSA MEF (inputs as known at 14:00 D-1)?

    python -u -m experiments.phase3_item5_forecast_eval [--ref cong | soft]

Reference = a PyPSA backcast MEF (actual inputs). --ref cong (default, 30 Nov) = the scoring MEF (soft cap + BE links
anchored on the DA nominations where congested, pypsa_model.SCORING_TAG); --ref soft = the cap7d_soft backcast of the
same model as the forecast runs (the 25-26 Nov reference: there the error is only the cost of forecasting the
inputs; with cong it also includes the anchoring the forecast model lacks). Variants scored (saved runs in
results/phase3/pypsa/): fc (all zones forecast), fc_be (BE forecast, other zones actual: decomposition), and two
persistence baselines on the reference MEF itself (same hour 2 days and 7 days earlier, as Phase 4).
Metrics per year, on hours where every variant has an MEF: MAE, bias, Pearson r, mean within-day Spearman rank
correlation, and the Phase 4 hour-picking metric (visualization_scripts.phase4_hour_picking.captured): share of the
best possible MEF reduction captured by shifting to the k lowest-forecast hours of each day, k = 4 and 8.
Writes results/phase3/item5_forecast_eval{suffix}.csv (suffix '' for cong, '_ref-soft' for soft).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import pypsa_model as pm
from visualization_scripts.phase4_hour_picking import captured

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3" / "pypsa"
OUT = ROOT / "results" / "phase3" / "item5_forecast_eval.csv"
BASE = pm.SOFT_TAG                     # prefix of the day-ahead (forecast-input) runs, all cap7d_soft
VARIANTS = {"fc": BASE + "_fc", "fc_be": BASE + "_fc-be"}
BRU = "Europe/Brussels"


def _mef(year: int, tag: str) -> pd.Series | None:
    f = RES / f"{year}_{tag}_hourly.csv"
    if not f.exists():
        return None
    h = pd.read_csv(f, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True)
    return h["mef_g_per_kwh"]


def ref_arg(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--ref", choices=tuple(pm.REF_TAGS), default="cong",
                    help="backcast MEF the signals are scored on (default: the scoring MEF)")


def out_path(out: Path, ref: str) -> Path:
    return out.with_name(out.stem + pm.ref_suffix(ref) + out.suffix)


def main():
    ap = argparse.ArgumentParser()
    ref_arg(ap)
    a = ap.parse_args()
    out_file = out_path(OUT, a.ref)
    print(f"reference: {a.ref} = {pm.REF_TAGS[a.ref]}")
    rows, cap_rows = [], []
    for year in (2022, 2023):
        ref = _mef(year, pm.REF_TAGS[a.ref])
        if ref is None:
            print(f"{year}: reference run missing, skipped")
            continue
        fcs = {"persist_2d": ref.shift(48, freq="h").reindex(ref.index),
               "persist_7d": ref.shift(168, freq="h").reindex(ref.index)}
        for name, tag in VARIANTS.items():
            m = _mef(year, tag)
            if m is None:
                print(f"{year} {name}: run missing ({tag}), skipped")
            else:
                fcs[name] = m.reindex(ref.index)
        df = pd.DataFrame({"actual": ref, **fcs}).dropna()
        day = df.index.tz_convert(BRU).tz_localize(None).normalize()
        for v in fcs:
            e = df[v] - df["actual"]
            sp = df.groupby(day).apply(lambda g: g[v].corr(g["actual"], method="spearman")).mean()
            rows.append({"year": year, "variant": v, "hours": len(df), "mean_actual": df["actual"].mean(),
                         "mean_forecast": df[v].mean(), "mae": e.abs().mean(), "bias": e.mean(),
                         "pearson_r": df[v].corr(df["actual"]), "within_day_spearman": sp})
        long = pd.concat([pd.DataFrame({"target": "mef", "variant": v, "timestamp": df.index, "day": day,
                                        "actual": df["actual"].to_numpy(), "q0.5": df[v].to_numpy()})
                          for v in fcs], ignore_index=True)
        for k in (4, 8):
            s, _ = captured(long, k)
            cap_rows.append(s.assign(year=year))
    out = pd.DataFrame(rows)
    if cap_rows:
        cap = pd.concat(cap_rows).pivot_table(index=["year", "variant"], columns="k", values="captured_pct")
        cap.columns = [f"captured_k{k}_pct" for k in cap.columns]
        out = out.merge(cap.reset_index(), on=["year", "variant"], how="left")
    out.to_csv(out_file, index=False, float_format="%.4g")
    with pd.option_context("display.width", 200):
        print(out.set_index(["year", "variant"]).round(2).to_string())
    print(f"\nsaved {out_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

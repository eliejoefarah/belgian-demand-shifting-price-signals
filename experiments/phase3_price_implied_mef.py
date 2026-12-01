"""Price-implied day-ahead MEF (30 Nov): read the marginal plant off tomorrow's published day-ahead prices.

    python -u -m experiments.phase3_price_implied_mef [--ref cong | soft]

Design and pre-fixed reading: temp_phase3_log.md, "Price-implied day-ahead MEF". Per hour:
- coupled set = BE + each of FR, NL, DE_LU whose observed day-ahead price is within TAU of BE's (SDAC results,
  published ~12:57 D-1, so known at the 14:00 D-1 cutoff; GB is not in SDAC and is left out);
- candidates = tranches of the coupled zones with available capacity > MIN_MW, plus a zero-cost, zero-emission
  "renewables" candidate;
- price_nearest: MEF = emission rate of the candidate whose marginal cost is closest to the BE price;
  price_soft: rates weighted by exp(-|cost - price| / SIGMA).
Day-ahead variants use the 14:00 D-1 inputs (pypsa_inputs_forecast: lagged fuel/CO2 prices, announced availability);
price_nearest_backcast uses the backcast inputs (diagnostic only, not computable day-ahead).
Scored like every item-5 signal: k=4 / k=8 captured % of a PyPSA backcast MEF (--ref: default the scoring MEF,
soft = the 30 Nov cap7d_soft reference) and within-day Spearman, on the hours where the ensemble mean, persistence and
the new signals all exist.
Writes results/phase3/price_implied_mef_eval{suffix}.csv and results/phase3/price_implied_mef_{year}_hourly{suffix}.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.phase3_item5_ensemble import BASE, _mef, ensemble
from experiments.phase3_item5_forecast_eval import ref_arg
from price_signals import pypsa_model as pm
from visualization_scripts.phase4_hour_picking import captured

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3"
NEIGHBOURS = ("FR", "NL", "DE_LU")
TAU = 1.0          # EUR/MWh: equal-price tolerance (as the coupling-aware test)
MIN_MW = 1.0       # a tranche with less available capacity cannot be marginal
SIGMA = 10.0       # EUR/MWh: width of the soft weighting
BRU = "Europe/Brussels"
N_ENS = 20


def _read(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def price_implied(year: int, inputs: str) -> pd.DataFrame:
    """Hourly price-implied MEF (g/kWh), nearest and soft, from data/{inputs}/{year}/."""
    d = ROOT / "data" / inputs / str(year)
    prices = _read(ROOT / "data" / "pypsa_inputs" / str(year) / "da_prices_observed.csv")
    tr = pd.read_csv(d / "tranches.csv").set_index("id")
    cost = _read(d / "cost_main.csv")[tr.index]
    avail = _read(d / "p_max_cap7d.csv").reindex(columns=tr.index)
    idx = cost.index.intersection(prices.index)
    cost, avail, prices = cost.loc[idx], avail.reindex(idx), prices.loc[idx]
    ef = tr["ef_t_per_mwh_el"].to_numpy() * 1000.0                      # g/kWh
    zone = tr["zone"].to_numpy()
    c, a = cost.to_numpy(), avail.fillna(0).to_numpy()
    p_be = prices["BE"].to_numpy()
    coupled = {z: ((prices[z] - prices["BE"]).abs() <= TAU).to_numpy() for z in NEIGHBOURS}
    near, soft, n_zones, marg_fuel = (np.full(len(idx), np.nan) for _ in range(4))
    fuel = tr["fuel"].to_numpy()
    fuel_code = {f: i for i, f in enumerate(sorted(set(fuel)) + ["renewables"])}
    for t in range(len(idx)):
        if not np.isfinite(p_be[t]):
            continue
        zs = {"BE"} | {z for z in NEIGHBOURS if coupled[z][t]}
        m = np.isin(zone, list(zs)) & (a[t] > MIN_MW) & np.isfinite(c[t])
        cc = np.append(c[t][m], 0.0)                                     # + renewables at zero cost
        ee = np.append(ef[m], 0.0)
        ff = np.append(fuel[m], "renewables")
        dist = np.abs(cc - p_be[t])
        j = int(np.argmin(dist))
        near[t], marg_fuel[t] = ee[j], fuel_code[ff[j]]
        w = np.exp(-dist / SIGMA)
        soft[t] = float((w * ee).sum() / w.sum()) if w.sum() > 0 else ee[j]
        n_zones[t] = len(zs)
    inv = {v: k for k, v in fuel_code.items()}
    return pd.DataFrame({"nearest": near, "soft": soft, "coupled_zones": n_zones,
                         "marginal_fuel": [inv.get(x) if np.isfinite(x) else None for x in marg_fuel]}, index=idx)


def main():
    ap = argparse.ArgumentParser()
    ref_arg(ap)
    a = ap.parse_args()
    sfx = pm.ref_suffix(a.ref)
    print(f"reference: {a.ref} = {pm.REF_TAGS[a.ref]}")
    rows = []
    for year in (2022, 2023):
        ref = _mef(year, pm.REF_TAGS[a.ref])
        ens = ensemble(year, N_ENS)
        fc = price_implied(year, "pypsa_inputs_forecast")
        bc = price_implied(year, "pypsa_inputs")
        da = _read(ROOT / "data" / "pypsa_inputs" / str(year) / "da_prices_observed.csv")["BE"]
        out = fc.rename(columns={"nearest": "price_nearest", "soft": "price_soft"})
        out["price_nearest_backcast"] = bc["nearest"].reindex(out.index)
        out["pypsa_backcast"] = ref.reindex(out.index)
        out.to_csv(RES / f"price_implied_mef_{year}_hourly{sfx}.csv", float_format="%.4g")
        sig = {"naive_persist_2d": ref.shift(48, freq="h").reindex(ref.index),
               "naive_persist_7d": ref.shift(168, freq="h").reindex(ref.index),
               "pypsa_dayahead": _mef(year, BASE + "_fc").reindex(ref.index),
               "da_price": da.reindex(ref.index),
               f"ensemble{N_ENS}_mean": ens["mean"].reindex(ref.index),
               "price_nearest": fc["nearest"].reindex(ref.index),
               "price_soft": fc["soft"].reindex(ref.index),
               "price_nearest_backcast": bc["nearest"].reindex(ref.index)}
        df = pd.DataFrame({"actual": ref, **sig}).dropna()
        day = df.index.tz_convert(BRU).tz_localize(None).normalize()
        for v in sig:
            long = pd.DataFrame({"target": "mef", "variant": v, "timestamp": df.index, "day": day,
                                 "actual": df["actual"].to_numpy(), "q0.5": df[v].to_numpy()})
            sp = df.groupby(day).apply(lambda g: g[v].corr(g["actual"], method="spearman")).mean()
            rows.append({"year": year, "signal": v, "hours": len(df),
                         "captured_k4_pct": captured(long, 4)[0]["captured_pct"].iloc[0],
                         "captured_k8_pct": captured(long, 8)[0]["captured_pct"].iloc[0],
                         "within_day_spearman": sp})
        fuels = fc.loc[fc.index.isin(df.index), "marginal_fuel"].value_counts(normalize=True).mul(100).round(1)
        print(f"{year}: {len(df)} h scored; price_nearest marginal fuel (% of hours): {fuels.to_dict()}")
        print(f"      coupled zones incl. BE (% of hours): "
              f"{fc['coupled_zones'].value_counts(normalize=True).mul(100).round(1).sort_index().to_dict()}")
    r = pd.DataFrame(rows)
    r.to_csv(RES / f"price_implied_mef_eval{sfx}.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200):
        print(r.pivot(index="signal", columns="year", values=["captured_k4_pct", "within_day_spearman"]).round(2))


if __name__ == "__main__":
    main()

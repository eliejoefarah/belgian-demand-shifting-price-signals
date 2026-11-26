"""Coupling-aware MEF (25 Nov): option (a) in hours Belgium was price-separated, PyPSA where it was coupled.

    python -u -m experiments.phase3_coupling_aware_mef

Design and pre-registered readings: temp_phase3_log.md, "Coupling-aware MEF". Per hour, the observed day-ahead
prices classify Belgium as separated from FR, NL and DE_LU (|p_BE - p_X| > tau for all), fully coupled (<= tau for
all) or partially coupled. Main tau = 1.0 EUR/MWh; sensitivities 0.01 and 0.5; partial hours -> PyPSA (main) or
option (a) (sensitivity).
Test 1 (price consistency, "better MEF"): implied marginal cost vs observed BE price. option (a): cost_main of its
marginal unit; PyPSA: its BE price; CA: option (a)'s in separated hours, PyPSA's otherwise.
Test 2 (signal): day-ahead CA (option (a) via model in separated hours, PyPSA _fc otherwise) vs CA backcast,
hours captured k = 4 / 8 (Phase 4 metric) and within-day Spearman, vs persistence of the CA backcast.
Writes results/phase3/coupling_aware_mef_price.csv and coupling_aware_mef_signal.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from visualization_scripts.phase4_hour_picking import captured

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BASE = "d10_floor_cost-main_pmax-cap7d_soft_link-0.99"
NEIGHBOURS = ("FR", "NL", "DE_LU")
TAUS = (1.0, 0.5, 0.01)
MAIN_TAU = 1.0
BRU = "Europe/Brussels"


def _read(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def regime(prices: pd.DataFrame, tau: float) -> pd.Series:
    """'separated' / 'full' / 'partial' per hour from observed DA prices (NaN prices -> NaN regime)."""
    eq = pd.DataFrame({x: (prices["BE"] - prices[x]).abs() <= tau for x in NEIGHBOURS})
    n = eq.sum(axis=1)
    r = pd.Series(np.where(n == 0, "separated", np.where(n == len(NEIGHBOURS), "full", "partial")), index=prices.index)
    return r.where(prices[["BE", *NEIGHBOURS]].notna().all(axis=1))


def load_year(year: int) -> pd.DataFrame:
    obs = _read(ROOT / "data" / "pypsa_inputs" / str(year) / "da_prices_observed.csv")
    a = _read(RES / "phase3" / f"grid_signals_{year}_hourly.csv")
    cost = _read(ROOT / "data" / "pypsa_inputs" / str(year) / "cost_main.csv")
    p = _read(RES / "phase3" / "pypsa" / f"{year}_{BASE}_hourly.csv")
    pf = _read(RES / "phase3" / "pypsa" / f"{year}_{BASE}_fc_hourly.csv")
    via = pd.read_parquet(RES / "phase4" / "mef_via_model_hourly.parquet")
    via.index = pd.to_datetime(via.index, utc=True)
    idx = p.index
    unit = a["marginal_unit"].reindex(idx)
    j = cost.columns.get_indexer("BE|gas|unit|" + unit.astype(str))          # -1: no marginal unit / unknown name
    c = cost.reindex(idx).to_numpy()
    a_cost = pd.Series(np.where(j >= 0, c[np.arange(len(idx)), np.maximum(j, 0)], np.nan), index=idx)
    df = pd.DataFrame({
        "p_obs": obs["BE"].reindex(idx),
        "a_mef": a["mef_g_per_kwh"].reindex(idx), "a_cost": a_cost,
        "p_mef": p["mef_g_per_kwh"], "p_price": p["price_BE"],
        "p_ok": (p["shedding_mw"] <= 1) & (p["dump_mw"] <= 1),
        "a_via": via["via_model"].reindex(idx), "p_fc": pf["mef_g_per_kwh"].reindex(idx),
    })
    for tau in TAUS:
        df[f"regime_{tau}"] = regime(obs.reindex(idx), tau)
    return df


def combine(df: pd.DataFrame, tau: float, partial: str, a_col: str, p_col: str) -> pd.Series:
    r = df[f"regime_{tau}"]
    use_a = (r == "separated") | ((r == "partial") & (partial == "option_a"))
    return df[a_col].where(use_a, df[p_col]).where(r.notna())


def price_test(df: pd.DataFrame, year: int) -> list[dict]:
    rows = []
    for tau in TAUS:
        for partial in ("pypsa", "option_a"):
            ca = combine(df, tau, partial, "a_cost", "p_price")
            m = df["p_obs"].notna() & df["a_cost"].notna() & df["p_ok"] & ca.notna()
            for reg in ("all", "separated", "partial", "full"):
                mm = m if reg == "all" else m & (df[f"regime_{tau}"] == reg)
                e = {k: (s[mm] - df.loc[mm, "p_obs"]).abs() for k, s in
                     (("option_a", df["a_cost"]), ("pypsa", df["p_price"]), ("coupling_aware", ca))}
                rows.append({"year": year, "tau": tau, "partial_rule": partial, "regime": reg, "hours": int(mm.sum()),
                             "share_pct": 100 * mm.sum() / m.sum(),
                             **{f"mae_{k}": v.mean() for k, v in e.items()},
                             **{f"median_ae_{k}": v.median() for k, v in e.items()}})
            sep = m & (df[f"regime_{tau}"] == "separated")
            rows[-4]["sep_price_below_a_cost_by_10_pct"] = 100 * float(
                (df.loc[sep, "p_obs"] < df.loc[sep, "a_cost"] - 10).mean())
    return rows


def signal_test(df: pd.DataFrame, year: int) -> list[dict]:
    rows = []
    day = df.index.tz_convert(BRU).tz_localize(None).normalize()
    for tau in TAUS:
        for partial in ("pypsa", "option_a"):
            ref = combine(df, tau, partial, "a_mef", "p_mef")
            fc = combine(df, tau, partial, "a_via", "p_fc")
            sig = {"coupling_aware_fc": fc, "persist_2d": ref.shift(48, freq="h").reindex(df.index),
                   "persist_7d": ref.shift(168, freq="h").reindex(df.index)}
            d = pd.DataFrame({"actual": ref, **sig}).dropna()
            dd = day[df.index.isin(d.index)]
            for v in sig:
                long = pd.DataFrame({"target": "mef", "variant": v, "timestamp": d.index, "day": dd,
                                     "actual": d["actual"].to_numpy(), "q0.5": d[v].to_numpy()})
                sp = d.groupby(dd).apply(lambda g: g[v].corr(g["actual"], method="spearman")).mean()
                rows.append({"year": year, "tau": tau, "partial_rule": partial, "variant": v, "hours": len(d),
                             "captured_k4_pct": captured(long, 4)[0]["captured_pct"].iloc[0],
                             "captured_k8_pct": captured(long, 8)[0]["captured_pct"].iloc[0],
                             "within_day_spearman": sp, "mae": (d[v] - d["actual"]).abs().mean()})
    return rows


def main():
    price, signal = [], []
    for year in (2022, 2023):
        df = load_year(year)
        print(f"{year}: regimes at tau=1.0 (% of hours):",
              (df["regime_1.0"].value_counts(normalize=True) * 100).round(1).to_dict(),
              f"| option (a) implied cost missing {int(df['a_cost'].isna().sum())} h, PyPSA slack {int((~df['p_ok']).sum())} h")
        price += price_test(df, year)
        signal += signal_test(df, year)
    pr, sg = pd.DataFrame(price), pd.DataFrame(signal)
    pr.to_csv(RES / "phase3" / "coupling_aware_mef_price.csv", index=False, float_format="%.4g")
    sg.to_csv(RES / "phase3" / "coupling_aware_mef_signal.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print("\nTest 1, price consistency (main: tau 1.0, partial -> PyPSA):")
        print(pr[(pr.tau == MAIN_TAU) & (pr.partial_rule == "pypsa")].set_index(["year", "regime"]).round(1).to_string())
        print("\nTest 1, sensitivities (all hours):")
        print(pr[pr.regime == "all"].set_index(["year", "tau", "partial_rule"])
              [["mae_option_a", "mae_pypsa", "mae_coupling_aware"]].round(1).to_string())
        print("\nTest 2, signal:")
        print(sg.set_index(["year", "tau", "partial_rule", "variant"]).round(2).to_string())
    print("\nsaved results/phase3/coupling_aware_mef_price.csv, coupling_aware_mef_signal.csv")


if __name__ == "__main__":
    main()

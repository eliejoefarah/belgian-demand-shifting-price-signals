"""Item 8, Step 0: is there value in looking past day D? (temp_phase4_log.md §23-24)

    python -u -m experiments.phase4_item8_horizon_value

Two parts, no forecasts (perfect foresight = upper bound):
1. Grid side. For each Brussels day D, the reduction from moving k hours of load from D's average hour to the k
   cleanest hours of a window = D (24 h) extended by L hours into the following days, L = 0, 12, 24, 48, 72, 96, 120,
   144 h. Extra value of L = sum_D R_L / sum_D R_0 - 1. Series: PyPSA backcast MEF (cap7d_soft, Delta 10; the Phase 5
   scoring MEF) and the BE gas share (ENTSO-E). Note: R_L grows with L by statistics alone (minimum of more hours),
   so this only bounds the value; what the devices can actually carry is part 2.
2. Device side: how long each device can carry energy.
   - EV: parking time per session (common/charging_sessions, det in hours), hours past the next local midnight.
   - Water heater: storage between its setpoints (volume x 4.186 x (high - low)) vs mean hourly hot-water energy.
   - Building: RC time constant tau = therm_res x therm_cap from the MPC calibrations present in
     results/calibration/, and the free-cooling time across the at-home comfort band (simugrid calc_comfort_range,
     ~19.2-24.2 C in winter) at outdoor 0 / 5 / 10 C: t = tau ln((T_up - T_out) / (T_low - T_out)).
Writes results/phase4/item8_horizon_value_{grid,devices}.csv.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals.carbon_intensity import gas_share
from price_signals.load_generation_mix import load_generation_mix

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "should_belgians_install_advanced_ems_paper" / "data"
OUT = ROOT / "results" / "phase4"
BRU = "Europe/Brussels"
LEADS = (0, 12, 24, 48, 72, 96, 120, 144)
KS = (4, 8)
MEF_TAG = "d10_floor_cost-main_pmax-cap7d_soft_link-0.99"


def series() -> dict[str, pd.Series]:
    out = {}
    mef = []
    for y in (2022, 2023):
        h = pd.read_csv(ROOT / "results" / "phase3" / "pypsa" / f"{y}_{MEF_TAG}_hourly.csv", index_col=0)
        h.index = pd.to_datetime(h.index, utc=True)
        mef.append(h["mef_g_per_kwh"])
    out["pypsa_mef"] = pd.concat(mef).sort_index()
    gs = []
    for y in (2022, 2023):
        mix = load_generation_mix(ROOT / "data" / f"entsoe_be_{y}_generation.csv")
        g = gas_share(mix)
        g.index = g.index.tz_convert("UTC")
        gs.append(g.resample("1h").mean())
    out["gas_share"] = pd.concat(gs).sort_index()
    return {k: v[~v.index.duplicated()] for k, v in out.items()}


def grid_value(s: pd.Series, name: str) -> list[dict]:
    s = s.dropna()
    loc = s.index.tz_convert(BRU)
    days = pd.DatetimeIndex(loc.tz_localize(None).normalize().unique())
    vals, idx = s.to_numpy(), loc
    rows = []
    starts = np.searchsorted(idx, [pd.Timestamp(d).tz_localize(BRU) for d in days])
    ends = np.searchsorted(idx, [pd.Timestamp(d + pd.Timedelta(days=1)).tz_localize(BRU) for d in days])
    last = idx[-1]
    for k in KS:
        red = {L: [] for L in LEADS}
        for d, a, b in zip(days, starts, ends):
            if b - a < 20:                               # incomplete day
                continue
            if pd.Timestamp(d + pd.Timedelta(days=1)).tz_localize(BRU) + pd.Timedelta(hours=max(LEADS)) > last:
                continue                                 # same days for every lead
            base = vals[a:b].mean()
            for L in LEADS:
                w = vals[a:min(b + L, len(vals))]
                red[L].append(base - np.sort(w)[:k].mean())
        r0 = np.sum(red[0])
        for L in LEADS:
            rows.append({"series": name, "k": k, "lead_h": L, "days": len(red[L]),
                         "reduction_mean": np.mean(red[L]), "extra_vs_day_pct": 100 * (np.sum(red[L]) / r0 - 1)})
    return rows


def grid_value_rolling(s: pd.Series, name: str) -> list[dict]:
    """MPC-consistent version: for every decision hour t, the realistic MPC's window ends at the next local midnight
    before 14:00 and at the one after from 14:00 on (MPCRealistic.update_horizon). Base window W0 = [t, end); extended
    W_L = [t, end + L). Reduction R_L(t) = mean(W0) - mean(k lowest of W_L); extra = sum_t R_L / sum_t R_0 - 1.
    Hourly decision points (the MPC re-plans every 15 min; hourly is enough for the bound)."""
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated()]
    loc = s.index.tz_convert(BRU)
    vals = s.to_numpy()
    midnight = (loc.tz_localize(None).normalize() + pd.Timedelta(days=1))
    end_local = midnight.where(loc.hour < 14, midnight + pd.Timedelta(days=1))
    end_utc = pd.DatetimeIndex(end_local).tz_localize(BRU, ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")
    ok = ~end_utc.isna() & (end_utc + pd.Timedelta(hours=max(LEADS)) <= s.index[-1])
    pos_end = {L: np.searchsorted(s.index, end_utc[ok] + pd.Timedelta(hours=L)) for L in LEADS}
    starts = np.where(ok)[0]
    rows = []
    for k in KS:
        red = {L: np.empty(len(starts)) for L in LEADS}
        for j, a in enumerate(starts):
            b0 = pos_end[0][j]
            base = vals[a:b0].mean()
            for L in LEADS:
                w = vals[a:pos_end[L][j]]
                red[L][j] = base - np.partition(w, min(k, len(w)) - 1)[:k].mean() if len(w) > k else base - w.min()
        r0 = red[0].sum()
        for L in LEADS:
            rows.append({"series": name, "k": k, "lead_h": L, "decision_hours": len(starts),
                         "reduction_mean": red[L].mean(), "extra_vs_mpc_window_pct": 100 * (red[L].sum() / r0 - 1)})
    return rows


def devices() -> list[dict]:
    rows = []
    # EV sessions
    det, past_midnight = [], []
    for f in sorted((PAPER / "common" / "charging_sessions").glob("*.csv")):
        d = pd.read_csv(f, index_col=0)
        d = d[d["det_0 (/)"] > 0]
        t = pd.to_datetime(d.index, utc=True).tz_convert(BRU)
        h = d["det_0 (/)"].to_numpy()
        det.extend(h)
        dep = t + pd.to_timedelta(h, unit="h")
        nxt = (t.tz_localize(None).normalize() + pd.Timedelta(days=1)).tz_localize(BRU, ambiguous="NaT",
                                                                                   nonexistent="shift_forward")
        past_midnight.extend(((dep - nxt) / pd.Timedelta(hours=1)).to_numpy())
    det, pm = np.array(det), np.array(past_midnight, dtype=float)
    rows += [{"device": "EV", "metric": m, "value": v} for m, v in {
        "sessions": len(det), "parking_h_p50": np.median(det), "parking_h_p90": np.quantile(det, 0.9),
        "parking_h_max": det.max(), "share_parking_gt_24h_pct": 100 * (det > 24).mean(),
        "share_parking_gt_48h_pct": 100 * (det > 48).mean(),
        "share_departing_after_next_midnight_pct": 100 * (pm > 0).mean(),
        "hours_past_next_midnight_p50_of_those": np.nanmedian(pm[pm > 0]),
        "hours_past_next_midnight_p90_of_those": np.nanquantile(pm[pm > 0], 0.9)}.items()]
    # water heaters
    reach = []
    for f in sorted((PAPER / "houses_belgium_500").glob("house_*.json"))[:500]:
        c = json.load(open(f))
        wh = [a for a in c["Assets"].values() if a["name"].startswith("WaterHeater")]
        if not wh:
            continue
        wh = wh[0]
        store_kwh = wh["volume"] * 1000 * 4.186 * (wh["high_setpoint"] - wh["low_setpoint"]) / 3600
        flow = pd.read_csv(f.parent / c["Environments"]["Environment_0"]["WaterHeater_0_flow"], index_col=0).iloc[:, 0]
        dt_s = 900.0
        mean_kw = (flow * dt_s * 1000 * 4.186 * (wh["low_setpoint"] - 10)).mean() / dt_s   # kJ/s, t_in ~10 C
        reach.append(store_kwh / mean_kw if mean_kw > 0 else np.nan)
    reach = np.array(reach)
    rows += [{"device": "water_heater", "metric": m, "value": v} for m, v in {
        "houses": int(np.isfinite(reach).sum()), "reach_h_p10": np.nanquantile(reach, 0.1),
        "reach_h_p50": np.nanmedian(reach), "reach_h_p90": np.nanquantile(reach, 0.9)}.items()]
    # buildings
    taus = []
    for f in sorted((ROOT / "results" / "calibration").glob("house_*_realistic_cal*.pkl")):
        cals = pickle.load(open(f, "rb"))[0]             # empty for houses without a heated building model
        if not cals:
            continue
        cal = cals[0]
        taus.append(cal["therm_res"] * cal["therm_cap"] / 3600)
    taus = np.array(taus)
    t_low, t_up = 19.2, 24.2                               # at-home band at t_ref ~5 C (calc_comfort_range)
    rows += [{"device": "building", "metric": "calibrations", "value": len(taus)},
             {"device": "building", "metric": "tau_h_p50", "value": np.median(taus) if len(taus) else np.nan},
             {"device": "building", "metric": "tau_h_min", "value": taus.min() if len(taus) else np.nan},
             {"device": "building", "metric": "tau_h_max", "value": taus.max() if len(taus) else np.nan}]
    for t_out in (0, 5, 10):
        coast = taus * np.log((t_up - t_out) / (t_low - t_out)) if len(taus) else np.array([np.nan])
        rows.append({"device": "building", "metric": f"coast_band_h_p50_Tout{t_out}", "value": np.median(coast)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ser = series()
    g = pd.DataFrame([r for name, s in ser.items() for r in grid_value(s, name)])
    g.to_csv(OUT / "item8_horizon_value_grid.csv", index=False, float_format="%.4g")
    gr = pd.DataFrame([r for name, s in ser.items() for r in grid_value_rolling(s, name)])
    gr.to_csv(OUT / "item8_horizon_value_grid_mpc_window.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 160):
        print("MPC rolling window (main):")
        print(gr.pivot_table(index=["series", "k"], columns="lead_h", values="extra_vs_mpc_window_pct").round(1).to_string())
        print("fixed day D window (as first planned):")
    d = pd.DataFrame(devices())
    d.to_csv(OUT / "item8_horizon_value_devices.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 160):
        print(g.pivot_table(index=["series", "k"], columns="lead_h", values="extra_vs_day_pct").round(1).to_string())
        print(g.groupby(["series", "k"])["days"].first().to_string())
        print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

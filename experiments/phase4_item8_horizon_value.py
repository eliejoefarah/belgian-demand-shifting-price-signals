"""Item 8, Step 0: is there value in looking past day D? (temp_phase4_log.md §23-24)

    python -u -m experiments.phase4_item8_horizon_value [--part all | constrained]

Three parts, no forecasts (perfect foresight = upper bound):
1. Grid side. For each Brussels day D, the reduction from moving k hours of load from D's average hour to the k
   cleanest hours of a window = D (24 h) extended by L hours into the following days, L = 0, 12, 24, 48, 72, 96, 120,
   144 h. Extra value of L = sum_D R_L / sum_D R_0 - 1. Series: PyPSA backcast MEF (pypsa_mef = the scoring MEF,
   anchored be_nom_cong since 30 Nov; pypsa_mef_soft = the cap7d_soft backcast used 26 Nov) and the BE gas share. Note: R_L grows with L by statistics alone (minimum of more hours),
   so this only bounds the value; what the devices can actually carry is part 2.
2. Device side: how long each device can carry energy.
   - EV: parking time per session (common/charging_sessions, det in hours), hours past the next local midnight.
   - Water heater: storage between its setpoints (volume x 4.186 x (high - low)) vs mean hourly hot-water energy.
   - Building: RC time constant tau = therm_res x therm_cap from the MPC calibrations present in
     results/calibration/, and the free-cooling time across the at-home comfort band (simugrid calc_comfort_range,
     ~19.2-24.2 C in winter) at outdoor 0 / 5 / 10 C: t = tau ln((T_up - T_out) / (T_low - T_out)).
3. Device-constrained bound (30 Nov, Julian's point 4: "take the allowed shifting windows into account to see the
   plateau"). Each device's baseline energy (Phase 2 real-price MPC fleet, results/fleet/baseline_realistic_{year},
   hourly kWh per house) may move only inside its own window, and only as far as the MPC window extended by L reaches:
   - water heater: energy used in hour t can be heated in s in [t - R_wh, t] (R_wh = the house's tank reach, part 2);
   - building heating: s in [t - R_b, t] (R_b = the house's band-coasting time at 5 C from its MPC calibration of the
     other year, fleet median if none);
   - EV: the session's energy anywhere in [arrival, min(departure, MPC window end at arrival + L)), at most 3.7 kWh
     per hour (charger), cleanest hours first; plug-in periods from the run (Charger_0.soc > 0, attributes stamped at
     step end -> shifted one step back);
   - water heater / building: s also needs t <= end(s) + L (t visible to the MPC at s, window extended by L); no
     power cap (upper bound).
   Reduction R_L = sum over houses and hours of E x (MEF_t - best allowed MEF); extra = R_L / R_0 - 1, per device and
   total, on the scoring MEF (NaN hours filled forward). Unconstrained counterpart = part 1 (MPC rolling window).
Writes results/phase4/item8_horizon_value_{grid,grid_mpc_window,devices,constrained}.csv.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import pypsa_model as pmod
from price_signals.carbon_intensity import gas_share
from price_signals.load_generation_mix import load_generation_mix

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "should_belgians_install_advanced_ems_paper" / "data"
OUT = ROOT / "results" / "phase4"
BRU = "Europe/Brussels"
LEADS = (0, 12, 24, 48, 72, 96, 120, 144)
KS = (4, 8)
MEF_TAGS = {"pypsa_mef": pmod.SCORING_TAG, "pypsa_mef_soft": pmod.SOFT_TAG}


def series() -> dict[str, pd.Series]:
    out = {}
    for name, tag in MEF_TAGS.items():
        out[name] = pd.concat([pmod.load_mef(y, tag) for y in (2022, 2023)]).sort_index()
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


# ------------------------------------------------------------------ part 3: device-constrained bound
FLEET = ROOT / "results" / "fleet"
EV_KWH_PER_H = 3.7
T_LOW, T_UP, T_OUT = 19.2, 24.2, 5.0


def mpc_window_end(index: pd.DatetimeIndex) -> np.ndarray:
    """Position (in `index`, hourly UTC) of the realistic MPC's window end for a decision at each hour: next local
    midnight before 14:00, the one after from 14:00 on (MPCRealistic.update_horizon); clipped to len(index)."""
    loc = index.tz_convert(BRU)
    midnight = loc.tz_localize(None).normalize() + pd.Timedelta(days=1)
    end_local = midnight.where(loc.hour < 14, midnight + pd.Timedelta(days=1))
    end_utc = pd.DatetimeIndex(end_local).tz_localize(BRU, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
    return np.searchsorted(index, end_utc)


class RangeMin:
    """O(1) minimum of a[lo..hi] (inclusive) for arrays of lo, hi (sparse table)."""

    def __init__(self, a: np.ndarray):
        self.t = [a.astype(float)]
        j = 1
        while (1 << j) <= len(a):
            p = self.t[-1]
            self.t.append(np.minimum(p[:-(1 << (j - 1))], p[(1 << (j - 1)):]))
            j += 1

    def __call__(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        k = np.floor(np.log2(hi - lo + 1)).astype(int)
        out = np.empty(len(lo))
        for kk in np.unique(k):
            m = k == kk
            out[m] = np.minimum(self.t[kk][lo[m]], self.t[kk][hi[m] - (1 << kk) + 1])
        return out


def house_reach(year: int) -> tuple[dict, dict]:
    """Water-heater reach and building coasting time (h) per house (part 2 definitions)."""
    wh, bld = {}, {}
    for n in range(500):
        f = PAPER / "houses_belgium_500" / f"house_{n}.json"
        c = json.load(open(f))
        w = [a for a in c["Assets"].values() if a["name"].startswith("WaterHeater")]
        if w:
            w = w[0]
            store = w["volume"] * 1000 * 4.186 * (w["high_setpoint"] - w["low_setpoint"]) / 3600
            flow = pd.read_csv(f.parent / c["Environments"]["Environment_0"]["WaterHeater_0_flow"], index_col=0).iloc[:, 0]
            mean_kw = (flow * 900.0 * 1000 * 4.186 * (w["low_setpoint"] - 10)).mean() / 900.0
            wh[n] = store / mean_kw if mean_kw > 0 else np.nan
        cal = ROOT / "results" / "calibration" / f"house_{n}_500_realistic_cal{2045 - year}.pkl"   # other year
        if cal.exists():
            cals = pickle.load(open(cal, "rb"))[0]
            if cals:
                tau = cals[0]["therm_res"] * cals[0]["therm_cap"] / 3600
                bld[n] = tau * np.log((T_UP - T_OUT) / (T_LOW - T_OUT))
    return wh, bld


def _ev_sessions(soc: pd.Series, index: pd.DatetimeIndex) -> list[tuple[int, int]]:
    """(arrival, departure) hour positions of the plug-in periods (soc > 0, one step back: stamped at step end)."""
    plugged = (soc.shift(-1).fillna(0) > 0).resample("1h").max().reindex(index).fillna(False).to_numpy()
    edges = np.diff(np.r_[0, plugged.astype(int), 0])
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def constrained_year(year: int) -> pd.DataFrame:
    mef = pmod.load_mef(year).ffill().bfill()
    idx = mef.index
    v = mef.to_numpy()
    rmq = RangeMin(v)
    end = mpc_window_end(idx)
    pos = np.arange(len(idx))
    wh_reach, bld_coast = house_reach(year)
    bld_default = float(np.nanmedian(list(bld_coast.values()))) if bld_coast else 2.5
    red = {(d, L): 0.0 for d in ("water_heater", "heating", "ev") for L in LEADS}
    base_kg = {d: 0.0 for d in ("water_heater", "heating", "ev")}
    run = FLEET / f"baseline_realistic_{year}"
    for n in range(500):
        p = pd.read_parquet(run / f"house_{n}_power.parquet", columns=["dhw_kw", "heating_kw", "ev_kw"])
        e = p.clip(lower=0).resample("1h").mean().reindex(idx).fillna(0.0)          # kWh per hour
        for dev, col, reach in (("water_heater", "dhw_kw", wh_reach.get(n, np.nan)),
                                ("heating", "heating_kw", bld_coast.get(n, bld_default))):
            E = e[col].to_numpy()
            on = np.where(E > 1e-9)[0]
            if len(on) == 0 or not np.isfinite(reach):
                continue
            base_kg[dev] += float((E[on] * v[on]).sum()) / 1000
            R = int(np.floor(reach))
            for L in LEADS:
                s_min = np.searchsorted(end + L, on, side="left")        # first s whose window (+L) reaches t
                lo = np.minimum(np.maximum(on - R, s_min), on)
                best = rmq(lo, on)
                red[(dev, L)] += float((E[on] * (v[on] - best)).sum()) / 1000
        E = e["ev_kw"].to_numpy()
        if E.sum() <= 1e-9:
            continue
        soc = pd.read_parquet(run / f"house_{n}_attributes.parquet", columns=["Charger_0.soc"])["Charger_0.soc"]
        soc.index = pd.to_datetime(soc.index, utc=True)
        for a, b in _ev_sessions(soc, idx):
            need = E[a:b].sum()
            if need <= 1e-9:
                continue
            base = float((E[a:b] * v[a:b]).sum())
            base_kg["ev"] += base / 1000
            for L in LEADS:
                hi = max(min(b, end[a] + L), a + 1)
                w = np.sort(v[a:hi])
                full = int(need // EV_KWH_PER_H)
                if full >= len(w):                                    # window too short: keep the baseline hours
                    best = base
                else:
                    best = EV_KWH_PER_H * w[:full].sum() + (need - full * EV_KWH_PER_H) * w[full]
                red[("ev", L)] += max(base - best, 0.0) / 1000
    rows = []
    for dev in ("water_heater", "heating", "ev", "total"):
        devs = ("water_heater", "heating", "ev") if dev == "total" else (dev,)
        r0 = sum(red[(d, 0)] for d in devs)
        bk = sum(base_kg[d] for d in devs)
        for L in LEADS:
            rl = sum(red[(d, L)] for d in devs)
            rows.append({"year": year, "device": dev, "lead_h": L, "baseline_t": bk / 1000, "reduction_t": rl / 1000,
                         "reduction_pct_of_baseline": 100 * rl / bk if bk else np.nan,
                         "extra_vs_mpc_window_pct": 100 * (rl / r0 - 1) if r0 else np.nan})
    return pd.DataFrame(rows)


def constrained() -> pd.DataFrame:
    c = pd.concat([constrained_year(y) for y in (2022, 2023)], ignore_index=True)
    c.to_csv(OUT / "item8_horizon_value_constrained.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200):
        print("device-constrained, extra reduction vs the MPC window (%), scoring MEF:")
        print(c.pivot_table(index=["year", "device"], columns="lead_h", values="extra_vs_mpc_window_pct").round(1).to_string())
        print("reduction as % of the devices' baseline emissions:")
        print(c.pivot_table(index=["year", "device"], columns="lead_h", values="reduction_pct_of_baseline").round(1).to_string())
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "constrained"), default="all")
    if ap.parse_args().part == "constrained":
        OUT.mkdir(parents=True, exist_ok=True)
        constrained()
        return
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
    constrained()


if __name__ == "__main__":
    main()

"""Item 5 (25 Nov): the 5-zone PyPSA inputs as known at 14:00 Brussels on D-1 (day-ahead forecast setup).

build_forecast_year(year) starts from the backcast inputs (data/pypsa_inputs/{year}/, pypsa_inputs.build_year) and
replaces everything that uses information after the cutoff; design and decisions: temp_phase3_log.md, "Item 5 ...
Step 2". Writes data/pypsa_inputs_forecast/{year}/ (scripts/build_pypsa_forecast_inputs.py):
- demand.csv, renewables.csv  per zone, MW. demand = load forecast + Z, Z = persistence of (observed model demand -
  observed load) = pumping + data residual - fixed non-renewable generation - boundary net import;
  renewables = wind + solar forecast + persistence of the other curtailable output (run-of-river, GB hydro).
  Load forecasts: FR/NL/DE_LU ENTSO-E day-ahead (A01); BE Elia week-ahead (Phase 4: the day-ahead 6PM is too late);
  GB Elexon NDF (latest run published by the cutoff) + NESO embedded wind and solar forecasts (same rule).
  Wind/solar: FR/NL/DE_LU ENTSO-E day-ahead (the 18:00 D-1 version: "up to 18:00 information", bound 1-4 % on
  BE); BE Elia 11AM; GB Elexon WINDFOR (metered wind) + NESO embedded (latest run by the cutoff).
  A missing forecast hour takes the previous day's forecast of the same hour, then persistence of the observed value.
- p_max.csv (announced availability, no floor at observed output), p_max_cap7d.csv (trailing 7-day cap + announced
  returns, from the forecast availability), p_min_floor.csv (unchanged: already cutoff-aware, 5.89).
  Outages known at the cutoff: ENTSO-E zones and BE as Phase 4 (planned maintenance known with its final dates,
  unplanned only from the first day whose cutoff is after the notice's creation); GB strict on REMIT (each revision
  applies from the first day whose cutoff is after its publish time until the next revision applies).
- cost_main.csv with lagged prices (prices.csv): gas of gas day D-2, EU/UK carbon held value of D-1, coal and oil
  of the previous month, GBP/EUR of D-2; constants unchanged.
- link_p_max.csv: p99 of the observed flow over the 30 days before the cutoff (min 7 days of history; before that,
  the backcast monthly p99: look-ahead in the first week of a year with no previous-year flows, logged).
- tranches.csv copied; checks.csv: forecast errors per component (MAE vs observed) and fallback counts.
Persistence (Z, other renewables) = mean of the same hour over the last 7 days for which it lies before the cutoff.
Every load and wind/solar forecast then gets a trailing 30-day linear correction to the observed definition (mos;
added 25 Nov after the NL definition gap: ENTSO-E NL actual solar 62 MW mean vs forecast 1,342).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import fuel_prices as fp
from price_signals import pypsa_inputs as pi
from price_signals import zone_fleets as zf
from price_signals import zone_inputs as zi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BACKCAST = DATA / "pypsa_inputs"
OUT = DATA / "pypsa_inputs_forecast"
TZ = "Europe/Brussels"
CUTOFF_HOUR = 14
ZONES = ("BE", "FR", "NL", "DE_LU", "GB")
LINK_DAYS, LINK_MIN_DAYS = 30, 7
MOS_DAYS, MOS_MIN_DAYS = 30, 7     # trailing linear correction of each forecast to the observed definition
Z_DAYS = 7                         # persistence of Z = mean of the same hour over the last 7 known days
GAS_LAG_H, FX_LAG_H, CO2_LAG_H = 48, 48, 24


# ---------------------------------------------------------------- cutoff helpers
def cutoff(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """For every UTC hour: 14:00 Brussels on the day before its Brussels delivery day, in UTC."""
    day = pd.DatetimeIndex(index.tz_convert(TZ).tz_localize(None).normalize())
    return (day - pd.Timedelta(days=1) + pd.Timedelta(hours=CUTOFF_HOUR)).tz_localize(TZ).tz_convert("UTC")


def first_delivery_day(t: pd.Series) -> pd.Series:
    """UTC start of the first Brussels delivery day D whose cutoff (14:00 D-1) is at or after t."""
    tl = pd.to_datetime(t, utc=True).dt.tz_convert(TZ)
    after = (tl.dt.hour * 60 + tl.dt.minute + (tl.dt.second > 0)) > CUTOFF_HOUR * 60
    day = tl.dt.tz_localize(None).dt.normalize() + pd.to_timedelta(1 + after.astype(int), unit="D")
    return day.dt.tz_localize(TZ).dt.tz_convert("UTC")


def persistence(s: pd.Series, index: pd.DatetimeIndex) -> tuple[pd.Series, int]:
    """Value of the same hour on the latest day for which it lies before the cutoff (24 h back, else 48 h).
    Hours with no such value (start of the series) take the first later known value; returns (series, count)."""
    s = s.sort_index()
    cut = cutoff(index)
    back = index - pd.Timedelta(hours=24)
    back = back.where(back < cut, index - pd.Timedelta(hours=48))
    out = pd.Series(s.reindex(back).to_numpy(float), index=index)
    n = int(out.isna().sum())
    return out.bfill().ffill(), n


def fill_forecast(fc: pd.Series, obs: pd.Series, index: pd.DatetimeIndex) -> tuple[pd.Series, int, int]:
    """Forecast on `index`; a missing hour takes the forecast of the same hour 24 h earlier (published before the
    cutoff), then persistence of the observed series. Returns (series, n from previous day, n from persistence)."""
    f = fc.reindex(index)
    n0 = int(f.isna().sum())
    f = f.fillna(pd.Series(fc.reindex(index - pd.Timedelta(hours=24)).to_numpy(float), index=index))
    n1 = int(f.isna().sum())
    f = f.fillna(persistence(obs, index)[0])
    return f, n0 - n1, n1


def persistence_mean(s: pd.Series, index: pd.DatetimeIndex, days: int = Z_DAYS) -> tuple[pd.Series, int]:
    """Mean of the same hour over the last `days` days for which it lies before the cutoff (24 h, 48 h, ... back).
    Hours with no such value take the first later known value; returns (series, count)."""
    s = s.sort_index()
    cut = cutoff(index)
    cols = []
    for k in range(1, days + 2):
        b = index - pd.Timedelta(hours=24 * k)
        cols.append(np.where(b < cut, s.reindex(b).to_numpy(float), np.nan))
    a = np.column_stack(cols)                                    # k = 1..days+1; the first `days` valid ones
    valid = ~np.isnan(a)
    rank = np.cumsum(valid, axis=1)
    a = np.where(valid & (rank <= days), a, np.nan)
    with np.errstate(all="ignore"):
        out = pd.Series(np.nanmean(a, axis=1), index=index)
    n = int(out.isna().sum())
    return out.bfill().ffill(), n


def mos(fc: pd.Series, obs: pd.Series, index: pd.DatetimeIndex) -> tuple[pd.Series, int]:
    """Trailing linear correction (model output statistics): per Brussels delivery day, OLS obs ~ a + b * fc over
    the MOS_DAYS days before its cutoff (only data published by then), applied to that day's forecast. Removes the
    definition gaps between a TSO forecast and the observed series the model is built on (e.g. NL solar, almost
    absent from the ENTSO-E NL actuals). Days with < MOS_MIN_DAYS of history keep the raw forecast (counted)."""
    df = pd.DataFrame({"f": fc.reindex(index), "o": obs.reindex(index)})
    cut = cutoff(index)
    day = pd.DatetimeIndex(index.tz_convert(TZ).tz_localize(None).normalize())
    out, n_raw = df["f"].copy(), 0
    for d in day.unique():
        m = day == d
        c = cut[m][0]
        w = df[(df.index >= c - pd.Timedelta(days=MOS_DAYS)) & (df.index < c)].dropna()
        if len(w) < MOS_MIN_DAYS * 24 or w["f"].std() == 0:
            n_raw += int(m.sum())
            continue
        b, a = np.polyfit(w["f"].to_numpy(), w["o"].to_numpy(), 1)
        out[m] = a + b * df.loc[m, "f"]
    return out, n_raw


def latest_run_by_cutoff(df: pd.DataFrame, value: str) -> pd.Series:
    """Versioned forecast rows (publishTime, start UTC, value): per start time, the latest run published at or
    before the cutoff of the start's delivery day."""
    d = df.copy()
    d["publishTime"] = pd.to_datetime(d["publishTime"], utc=True)
    d["start"] = pd.to_datetime(d["start"], utc=True)
    d = d[d["publishTime"] <= cutoff(pd.DatetimeIndex(d["start"]))]
    d = d.sort_values("publishTime").drop_duplicates("start", keep="last")
    return d.set_index("start")[value].sort_index()


# ---------------------------------------------------------------- forecasts per zone
def entsoe_forecast(zone: str, year: int, kind: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    d = pd.read_csv(DATA / f"entsoe_{zone.lower()}_{year}_{kind}_forecast_dayahead.csv", index_col=0)
    return zi.to_hourly(d, index)


def elia(name: str, col: str, years, index: pd.DatetimeIndex) -> pd.Series:
    """Elia file -> hourly UTC (summed over regions / on-offshore rows, mean over the hour), as Phase 4."""
    parts = []
    for y in years:
        p = DATA / f"elia_{name}_{y}.csv"
        if p.exists():
            d = pd.read_csv(p, encoding="utf-8-sig")
            d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
            parts.append(d.groupby("datetime")[col].sum(min_count=1))
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()].resample("1h").mean().reindex(index)


def gb_forecasts(year: int, index: pd.DatetimeIndex) -> pd.DataFrame:
    """GB: NDF (national demand), WINDFOR (metered wind), NESO embedded wind and solar: latest run by the cutoff."""
    raw = DATA / "raw" / "gb"
    ndf = pd.read_csv(raw / f"elexon_ndf_published_{year}.csv").rename(columns={"startTime": "start"})
    wf = pd.read_csv(raw / f"elexon_windfor_published_{year}.csv").rename(columns={"startTime": "start"})
    emb = []
    for y in (year - 1, year):
        p = raw / f"neso_embedded_archive_{y}.csv"
        if p.exists():
            e = pd.read_csv(p, usecols=["DATE_GMT", "TIME_GMT", "EMBEDDED_WIND_FORECAST", "EMBEDDED_SOLAR_FORECAST",
                                        "Forecast_Datetime"])
            end = pd.to_datetime(e["DATE_GMT"], utc=True) + pd.to_timedelta(e["TIME_GMT"])
            emb.append(pd.DataFrame({"start": end - pd.Timedelta(minutes=30), "publishTime": e["Forecast_Datetime"],
                                     "wind": e["EMBEDDED_WIND_FORECAST"], "solar": e["EMBEDDED_SOLAR_FORECAST"]}))
    emb = pd.concat(emb, ignore_index=True)
    emb = emb[(emb["start"] >= index[0] - pd.Timedelta(days=1)) & (emb["start"] <= index[-1] + pd.Timedelta(days=1))]
    out = pd.DataFrame({"nd": latest_run_by_cutoff(ndf, "demand"), "wind_metered": latest_run_by_cutoff(wf, "generation")})
    e_w, e_s = latest_run_by_cutoff(emb, "wind"), latest_run_by_cutoff(emb, "solar")
    out = out.join(pd.DataFrame({"embedded_wind": e_w, "embedded_solar": e_s}), how="outer")
    return out.resample("1h").mean().reindex(index)


def observed_components(year: int, index: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Observed load (forecast target definition), wind+solar per zone, and the backcast model demand/renewables."""
    bal = pd.read_csv(BACKCAST / str(year) / "balance.csv", index_col=0)
    bal.index = pd.to_datetime(bal.index, utc=True)
    demand = pd.DataFrame({z: bal[f"{z}|net_load"] + bal[f"{z}|fixed_renewable"] for z in ZONES})
    ren = pd.DataFrame({z: bal[f"{z}|fixed_renewable"] for z in ZONES})
    load, ws = {}, {}
    for z in ("BE", "FR", "NL", "DE_LU"):
        load[z] = zi.entsoe_load(z, year, index)[0]
        g = zi.entsoe_generation(z, year, index)[0]
        ws[z] = g[[c for c in ("Wind Onshore", "Wind Offshore", "Solar") if c in g]].sum(axis=1)
    neso = zi.gb_neso(year, index)
    fuelhh = zi.gb_fuelhh(year, index)[0]
    load["GB"] = neso["nd"] + neso["embedded_wind"] + neso["embedded_solar"]
    ws["GB"] = fuelhh["WIND"] + neso["embedded_wind"] + neso["embedded_solar"]
    return {"demand": demand, "renewables": ren, "load": pd.DataFrame(load), "wind_solar": pd.DataFrame(ws)}


def forecast_load_and_ws(year: int, index: pd.DatetimeIndex, checks: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    load_fc, ws_fc = {}, {}
    for z in ("FR", "NL", "DE_LU"):
        load_fc[z] = entsoe_forecast(z, year, "load", index).iloc[:, 0]
        ws = entsoe_forecast(z, year, "wind_solar", index)
        ws_fc[z] = ws.sum(axis=1, min_count=1)
    load_fc["BE"] = elia("load", "weekaheadforecast", (year - 1, year, year + 1), index)
    ws_fc["BE"] = (elia("wind", "dayahead11hforecast", (year - 1, year, year + 1), index)
                   + elia("solar", "dayahead11hforecast", (year - 1, year, year + 1), index))
    gb = gb_forecasts(year, index)
    load_fc["GB"] = gb["nd"] + gb["embedded_wind"] + gb["embedded_solar"]
    ws_fc["GB"] = gb["wind_metered"] + gb["embedded_wind"] + gb["embedded_solar"]
    return pd.DataFrame(load_fc)[list(ZONES)], pd.DataFrame(ws_fc)[list(ZONES)]


# ---------------------------------------------------------------- availability known at the cutoff
def known_segments(o: pd.DataFrame, planned_known: bool = True) -> pd.DataFrame:
    """ENTSO-E notices (latest revision; start, end, lost_mw, created_doc_time, businesstype) -> segments clipped to
    the delivery days for which the notice was known at the cutoff (Phase 4 rule)."""
    s = o.copy()
    ks = first_delivery_day(s["created_doc_time"])
    if planned_known:
        ks = ks.where(~s["businesstype"].eq("Planned maintenance"), pd.Timestamp("1900-01-01", tz="UTC"))
    s["start"] = np.maximum(s["start"], ks)
    return s[s["end"] > s["start"]]


def gb_known_segments(units: pd.Series) -> pd.DataFrame:
    """GB REMIT, strict: every revision (publishTime) applies from the first delivery day whose cutoff follows its
    publication until the next revision of the same notice applies; a Dismissed revision removes the notice.
    Segments (plant_type, start, end, lost_mw) as zone_inputs.gb_remit_segments (outage profile if given)."""
    import json
    rows = []
    for f in sorted((DATA / "raw" / "gb" / "elexon_remit").glob("remit_published_*.jsonl")):
        with f.open() as fh:
            for line in fh:
                r = json.loads(line)
                if (r.get("eventType") == "Production unavailability" and r.get("biddingZone") == "10YGB----------A"
                        and r.get("affectedUnit") in set(units)):
                    rows.append(r)
    d = pd.DataFrame(rows).sort_values(["mrid", "revisionNumber", "publishTime"])
    d = d.drop_duplicates(["mrid", "revisionNumber"], keep="last").reset_index(drop=True)
    d["valid_from"] = first_delivery_day(d["publishTime"])
    d["valid_to"] = d.groupby("mrid")["valid_from"].shift(-1)
    d = d[(d["eventStatus"] != "Dismissed") & ~(d["valid_to"] <= d["valid_from"])]
    out = []
    for r in d.itertuples(index=False):
        prof = r.outageProfile if isinstance(r.outageProfile, list) and r.outageProfile else None
        parts = ([(p["startTime"], p["endTime"], r.normalCapacity - p["capacity"]) for p in prof] if prof
                 else [(r.eventStartTime, r.eventEndTime, r.normalCapacity - r.availableCapacity)])
        out += [(r.fuelType, a, b, v, r.valid_from, r.valid_to) for a, b, v in parts]
    s = pd.DataFrame(out, columns=["plant_type", "start", "end", "lost_mw", "valid_from", "valid_to"])
    s["start"], s["end"] = pd.to_datetime(s["start"], utc=True), pd.to_datetime(s["end"], utc=True)
    s["valid_to"] = pd.to_datetime(s["valid_to"], utc=True).fillna(pd.Timestamp("2100-01-01", tz="UTC"))
    s["lost_mw"] = pd.to_numeric(s["lost_mw"], errors="coerce").clip(lower=0)
    s = s.dropna(subset=["lost_mw", "start", "end"])
    s["start"] = np.maximum(s["start"], pd.to_datetime(s["valid_from"], utc=True))
    s["end"] = np.minimum(s["end"], s["valid_to"])
    return s[s["end"] > s["start"]]


# ---------------------------------------------------------------- prices and link limits
def lagged_prices(year: int, index: pd.DatetimeIndex, checks: list) -> pd.DataFrame:
    """Hourly prices as known at the cutoff: gas D-2, carbon D-1, coal/oil previous month, FX D-2."""
    cur = pd.read_csv(BACKCAST / str(year) / "prices.csv", index_col=0)
    cur.index = pd.to_datetime(cur.index, utc=True)
    try:
        prev = fp.hourly_prices(year - 1)
        hist = pd.concat([prev[prev.index < cur.index[0]], cur]).sort_index()
    except Exception as e:                      # previous year's raw prices not available: back-fill, logged
        checks.append({"zone": "all", "item": "prices_previous_year", "value": 0, "unit": "",
                       "note": f"not available ({type(e).__name__}); first 1-2 days back-filled"})
        hist = cur
    out = cur.copy()

    def lag(col, hours):
        s = pd.Series(hist[col].reindex(index - pd.Timedelta(hours=hours)).to_numpy(float), index=index)
        return s.bfill()

    for c in [c for c in cur if c.startswith("gas_")]:
        out[c] = lag(c, GAS_LAG_H)
    for c in ("co2_eu", "co2_gb"):
        out[c] = lag(c, CO2_LAG_H)
    out["fx_gbp_per_eur"] = lag("fx_gbp_per_eur", FX_LAG_H)
    monthly = fp.coal_oil_eur_per_mwh_monthly()
    month = index.tz_convert(TZ).tz_localize(None).to_period("M") - 1
    for c in ("hard_coal", "oil"):
        out[c] = pd.Series(month.map(monthly[c]).to_numpy(float), index=index)
    for c in out:
        checks.append({"zone": "all", "item": f"price_lag_mae|{c}", "value": float((out[c] - cur[c]).abs().mean()),
                       "unit": "EUR/MWh_th or EUR/t", "note": f"mean actual {cur[c].mean():.2f}"})
    return out


def trailing_link_limits(year: int, index: pd.DatetimeIndex, checks: list) -> pd.DataFrame:
    d = BACKCAST / str(year)
    flows = pd.read_csv(d / "flows_observed.csv", index_col=0)
    flows.index = pd.to_datetime(flows.index, utc=True)
    back = pd.read_csv(d / "link_p_max.csv", index_col=0)
    back.index = pd.to_datetime(back.index, utc=True)
    prev = BACKCAST / str(year - 1) / "flows_observed.csv"
    if prev.exists():
        p = pd.read_csv(prev, index_col=0)
        p.index = pd.to_datetime(p.index, utc=True)
        flows = pd.concat([p[p.index < flows.index[0]], flows]).sort_index()
    cut = cutoff(index)
    out = {}
    for col in back.columns:
        roll = flows[col].rolling(f"{LINK_DAYS * 24}h", closed="left", min_periods=LINK_MIN_DAYS * 24).quantile(pi.LINK_QUANTILE)
        s = pd.Series(roll.reindex(cut).to_numpy(float), index=index)
        n = int(s.isna().sum())
        out[col] = s.fillna(back[col])
        checks.append({"zone": col, "item": "link_limit_backcast_fallback_h", "value": n, "unit": "h",
                       "note": "fewer than 7 days of flows before the cutoff: backcast monthly p99 (look-ahead)"})
        checks.append({"zone": col, "item": "link_limit_mean_mw", "value": float(out[col].mean()), "unit": "MW",
                       "note": f"backcast {back[col].mean():.0f}"})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- main
def build_forecast_year(year: int) -> dict[str, pd.DataFrame]:
    d = BACKCAST / str(year)
    index = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(d / "balance.csv", index_col=0, usecols=[0]).index, utc=True))
    checks: list[dict] = []

    def chk(zone, item, value, unit="", note=""):
        checks.append({"zone": zone, "item": item, "value": value, "unit": unit, "note": note})

    # demand and renewables
    obs = observed_components(year, index)
    load_fc, ws_fc = forecast_load_and_ws(year, index, checks)
    demand, ren = {}, {}
    for z in ZONES:
        lf_raw, n_prev, n_pers = fill_forecast(load_fc[z], obs["load"][z], index)
        wf_raw, m_prev, m_pers = fill_forecast(ws_fc[z], obs["wind_solar"][z], index)
        lf, k_l = mos(lf_raw, obs["load"][z], index)
        wf, k_w = mos(wf_raw, obs["wind_solar"][z], index)
        wf = wf.clip(lower=0)
        zcomp, nz = persistence_mean(obs["demand"][z] - obs["load"][z], index)
        other_ren, nr = persistence_mean((obs["renewables"][z] - obs["wind_solar"][z]).clip(lower=0), index)
        chk(z, "load_fc_raw_mae_mw", float((lf_raw - obs["load"][z]).abs().mean()), "MW", "before MOS")
        chk(z, "wind_solar_fc_raw_mae_mw", float((wf_raw - obs["wind_solar"][z]).abs().mean()), "MW", "before MOS")
        chk(z, "mos_raw_hours", k_l + k_w, "h", "fewer than 7 days of history: raw forecast kept")
        chk(z, "z_mean_mw", float((obs["demand"][z] - obs["load"][z]).mean()), "MW",
            "Z = pumping + residual - fixed non-renewable - boundary net import")
        chk(z, "z_fc_mae_mw", float((zcomp - (obs["demand"][z] - obs["load"][z])).abs().mean()), "MW", "7-day mean persistence")
        demand[z] = lf + zcomp
        ren[z] = (wf + other_ren).clip(lower=0)
        chk(z, "load_fc_mae_mw", float((lf - obs["load"][z]).abs().mean()), "MW", f"mean load {obs['load'][z].mean():.0f}")
        chk(z, "load_fc_bias_mw", float((lf - obs["load"][z]).mean()), "MW")
        chk(z, "wind_solar_fc_mae_mw", float((wf - obs["wind_solar"][z]).abs().mean()), "MW",
            f"mean {obs['wind_solar'][z].mean():.0f}")
        chk(z, "wind_solar_fc_bias_mw", float((wf - obs["wind_solar"][z]).mean()), "MW")
        chk(z, "demand_fc_mae_mw", float((demand[z] - obs["demand"][z]).abs().mean()), "MW", "load fc (MOS) + persistence of Z")
        chk(z, "renewables_fc_mae_mw", float((ren[z] - obs["renewables"][z]).abs().mean()), "MW")
        chk(z, "fallback_h", n_prev + n_pers + m_prev + m_pers, "h",
            f"load prev-day {n_prev}, persistence {n_pers}; wind/solar prev-day {m_prev}, persistence {m_pers}")
        chk(z, "persistence_no_history_h", nz + nr, "h", "start of year: first later value used (look-ahead <= 2 days)")
    demand, ren = pd.DataFrame(demand), pd.DataFrame(ren)

    # availability known at the cutoff
    tr = pd.read_csv(d / "tranches.csv")
    p_max_b = pd.read_csv(d / "p_max.csv", index_col=0)
    p_max_b.index = pd.to_datetime(p_max_b.index, utc=True)
    p_max, p_cap = p_max_b.copy(), p_max_b.copy()
    for zone in ("FR", "NL", "DE_LU"):
        gen = zi.entsoe_generation(zone, year, index)[0]
        cap = zi.entsoe_capacity(zone, year)
        lost = zi.lost_mw_by(known_segments(zi.entsoe_outages(zone, year)), "plant_type", index)
        prev = pi.previous_year(lambda: zi.entsoe_generation(zone, year - 1, fp.hourly_index(year - 1))[0])
        for t in tr.loc[tr["zone"] == zone, "entsoe_type"].unique():
            lt = lost[t] if t in lost else pd.Series(0.0, index=index)
            ann = pi.announced_availability(cap.get(t, 0.0), lt, gen[t])
            if (zone, t) in pi.CLOSURES:
                ann[index >= pi.CLOSURES[(zone, t)]] = 0.0
            capped, _ = pi.capped_availability(ann, ann, gen[t], prev[t] if prev is not None and t in prev else None)
            for r in tr[(tr["zone"] == zone) & (tr["entsoe_type"] == t)].itertuples(index=False):
                p_max[r.id], p_cap[r.id] = ann * r.share, capped * r.share
            chk(zone, f"avail_fc_mean_mw|{t}", float(ann.mean()), "MW",
                f"backcast {p_max_b[tr.loc[(tr['zone'] == zone) & (tr['entsoe_type'] == t), 'id']].sum(axis=1).mean():.0f}")
    # GB
    notices = zi.gb_remit()
    units_gb = zi.gb_units(notices, year)
    lost_gb = zi.lost_mw_by(gb_known_segments(units_gb["unit"]), "plant_type", index)
    cap_gb = units_gb.groupby("plant_type")["capacity_mw"].sum()
    fuelhh = zi.gb_fuelhh(year, index)[0]
    gb_gen = fuelhh[[c for c in fuelhh if not c.startswith("INT")]].T.groupby(lambda c: zi.GB_FUELHH_TYPES[c]).sum().T
    for t in tr.loc[tr["zone"] == "GB", "entsoe_type"].unique():
        lt = lost_gb[t] if t in lost_gb else pd.Series(0.0, index=index)
        ann = pi.announced_availability(cap_gb.get(t, 0.0), lt, gb_gen[t])
        capped, _ = pi.capped_availability(ann, ann, gb_gen[t])
        for r in tr[(tr["zone"] == "GB") & (tr["entsoe_type"] == t)].itertuples(index=False):
            p_max[r.id], p_cap[r.id] = ann * r.share, capped * r.share
        chk("GB", f"avail_fc_mean_mw|{t}", float(ann.mean()), "MW", "REMIT strict (all revisions by publishTime)")
    # BE merit units (uncapped, as in option (a))
    from price_signals import dispatch_model as dm
    from price_signals.units import load_units
    merit = load_units(year, method="measured")
    merit = merit[merit["role"] == "merit"].reset_index(drop=True)
    be_gen = dm.load_unit_generation(year, merit).reindex(index).fillna(0.0)
    o = dm.load_outages(year)
    o = o[o["production_resource_id"].isin(merit["eic"])]
    lost_be = zi.lost_mw_by(known_segments(o), "production_resource_id", index)
    capmw = np.maximum(merit[f"capacity_mw_{year}"].to_numpy(), be_gen[merit["unit"]].max().to_numpy())
    for u, eic, c in zip(merit["unit"], merit["eic"], capmw):
        tid = f"BE|gas|unit|{u}"
        lt = lost_be[eic] if eic in lost_be else pd.Series(0.0, index=index)
        p_max[tid] = p_cap[tid] = (c - lt).clip(lower=0, upper=c)
    chk("BE", "avail_fc_mean_mw|merit", float(p_max[tr.loc[tr["zone"] == "BE", "id"]].sum(axis=1).mean()), "MW",
        f"backcast {p_max_b[tr.loc[tr['zone'] == 'BE', 'id']].sum(axis=1).mean():.0f}")

    p_min = pd.read_csv(d / "p_min_floor.csv", index_col=0)
    p_min.index = pd.to_datetime(p_min.index, utc=True)
    prices = lagged_prices(year, index, checks)
    cost = zf.marginal_cost(tr, prices)
    links = trailing_link_limits(year, index, checks)
    return {"demand": demand, "renewables": ren, "tranches": tr, "p_max": p_max[tr["id"]],
            "p_max_cap7d": p_cap[tr["id"]], "p_min_floor": p_min[tr["id"]], "cost_main": cost[tr["id"]],
            "link_p_max": links, "prices": prices, "checks": pd.DataFrame(checks)}

"""Item 6, flow-based coupling, probe 3: does the constraint convention hold across seasons and in CWE?

    python scripts/probe_jao_fb3.py

Convention found in probe 2 (temp_phase3_log.md): for each binding (active) Core constraint c in hour h,
RAM_c = sum_z PTDF_cz NP_z(h), with NP = JAO published net positions of ALL hubs incl. the ALEGrO virtual hubs
ALBE/ALDE, same hour label. On 2023-01-17, 84 % of the 92 binding constraints close within 2 MW; the rest sit in
4 evening hours where ALEGrO (DE_AL_import / BE_AL_export) and PST Zandvliet bind together.

Core days (one per season, both years of Core): per day 2 requests (net positions + active constraints) and the
presolved final domain at 4 hours (06, 12, 18, 23 h; 2 requests each) to count violations (RAM - sum PTDF*NP < -2 MW).
CWE day 2022-03-01 (no active-constraint endpoint): presolved final domain, all 24 h, min slack and near-binding.
Prints one summary line per day plus the open-gap constraints; saves data/raw/jao/probe3_summary.csv and
probe3_open_gaps.csv. About 60 JAO requests in total (limit 100 per minute).
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "jao"
CORE_DAYS = ["2022-07-13", "2022-10-12", "2023-01-17", "2023-04-12", "2023-07-12", "2023-10-11"]
CWE_DAY = "2022-03-01"
CHECK_HOURS = (6, 12, 18, 23)
TOL = 2.0


def _np_of(npv: pd.Series, z: str) -> float:
    key = {"DE": "DE_LU"}.get(z, z)
    v = npv.get(key)
    return 0.0 if v is None or pd.isna(v) else float(v)


def flows(df: pd.DataFrame, npv: pd.Series, prefix: str = "ptdf_") -> np.ndarray:
    f = np.zeros(len(df))
    for col in [c for c in df.columns if c.lower().startswith(prefix.lower())]:
        z = col[len(prefix):]
        f += pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy() * _np_of(npv, z)
    return f


def core_day(c, day: str, summary: list, gaps: list):
    d = pd.Timestamp(day, tz="Europe/Brussels")
    npd = c.query_net_position(d)
    act = c.query_active_constraints(d)
    g = []
    for h in sorted(set(act.index)):
        a = act.loc[[h]]
        gap = a["ram"].to_numpy(float) - flows(a, npd.loc[h])
        g += list(gap)
        for (_, r), x in zip(a.iterrows(), gap):
            if abs(x) > TOL:
                gaps.append({"day": day, "hour": str(h), "cnec": r.get("cnec_name"), "direction": r.get("direction"),
                             "tso": r.get("tso"), "shadow_price": r.get("shadow_price"), "gap_mw": round(x, 1)})
    g = np.array(g)
    viol, near = 0, 0
    for hh in CHECK_HOURS:
        mtu = d + pd.Timedelta(hours=hh)
        dom = c.query_final_domain(mtu, presolved=True)
        dom = dom[pd.to_numeric(dom["ram"], errors="coerce").notna()]
        s = dom["ram"].to_numpy(float) - flows(dom, npd.loc[mtu])
        viol += int((s < -TOL).sum())
        near += int((np.abs(s) <= TOL).sum())
    open_hours = len({x["hour"] for x in gaps if x["day"] == day})
    summary.append({"day": day, "region": "Core", "binding": len(g),
                    "binding_closed_pct": round(100 * float((np.abs(g) <= TOL).mean()), 1) if len(g) else np.nan,
                    "hours_with_open_gap": open_hours, "violations_4h": viol, "near_binding_4h": near})
    print(summary[-1], flush=True)


def cwe_day(summary: list):
    try:
        from jao.CWE import JaoUtilityToolCSVClient
        cwe = JaoUtilityToolCSVClient()
        dom = cwe.query_final_flowbased_domain(CWE_DAY)
        npd = cwe.query_cwe_net_position(CWE_DAY, CWE_DAY)
    except Exception as e:
        print(f"CWE {CWE_DAY} failed: {type(e).__name__}: {e}")
        return
    dom = dom[dom["Presolved"].astype(str).str.lower() == "true"]
    viol, near, mins = 0, 0, []
    for h in sorted(set(dom.index)):
        x = dom.loc[[h]]
        s = pd.to_numeric(x["RAM"], errors="coerce").to_numpy(float) - flows(x, npd.loc[h], prefix="PTDF_")
        viol += int((s < -TOL).sum())
        near += int((np.abs(s) <= TOL).sum())
        mins.append(float(np.nanmin(s)))
    summary.append({"day": CWE_DAY, "region": "CWE", "binding": np.nan, "binding_closed_pct": np.nan,
                    "hours_with_open_gap": np.nan, "violations_4h": viol, "near_binding_4h": near,
                    "cwe_hours_with_a_near_binding": int(sum(m <= TOL for m in mins)), "cwe_min_slack": round(min(mins), 1)})
    print(summary[-1], flush=True)


def main():
    from jao import JaoPublicationToolPandasClient
    c = JaoPublicationToolPandasClient()
    summary, gaps = [], []
    for day in CORE_DAYS:
        try:
            core_day(c, day, summary, gaps)
        except Exception as e:
            print(f"Core {day} failed: {type(e).__name__}: {e}", flush=True)
    cwe_day(summary)
    RAW.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(RAW / "probe3_summary.csv", index=False)
    pd.DataFrame(gaps).to_csv(RAW / "probe3_open_gaps.csv", index=False)
    if gaps:
        gp = pd.DataFrame(gaps)
        print("\nopen gaps by constraint (count):")
        print(gp.groupby(["cnec", "direction"]).size().sort_values(ascending=False).head(15).to_string())
    print("\nsaved data/raw/jao/probe3_summary.csv, probe3_open_gaps.csv")


if __name__ == "__main__":
    main()

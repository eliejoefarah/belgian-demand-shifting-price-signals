"""Item 6, flow-based coupling, probe 2: check the sign conventions of JAO's Core domain against the market result,
and retry the pre-Core CWE domain.

    python scripts/probe_jao_fb2.py

Needs jao-py (installed) and, for CWE, `pip install suds-community lxml pillow` (jao-py CWE requirements).
Uses data/raw/jao/probe_core_presolved_2023-01-17T18.csv from probe 1.

Core check (2023-01-17 18:00 Brussels): with the market's own net positions (JAO netPos, all hubs incl. the
ALEGrO virtual hubs ALBE / ALDE), every presolved constraint must satisfy sum_z PTDF_cz NP_z <= RAM_c, and the
constraints JAO reports as active (shadow price > 0) must be (nearly) binding. Tried for several conventions
(with/without the ALEGrO hubs, flipped sign); the right one has no violation and binding active constraints.
CWE (2022-03-01): final flow-based domain and net positions via the deprecated utility tool (CSV client).
Saves raw tables to data/raw/jao/probe2_*.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "jao"
MTU = pd.Timestamp("2023-01-17 18:00", tz="Europe/Brussels")
DAY = pd.Timestamp("2023-01-17", tz="Europe/Brussels")


def core_check():
    from jao import JaoPublicationToolPandasClient
    c = JaoPublicationToolPandasClient()
    np_day = c.query_net_position(DAY)
    np_day.to_csv(RAW / "probe2_core_netpos_2023-01-17.csv")
    print("net position table:", np_day.shape, "columns:", list(np_day.columns))
    row = np_day.loc[np_day.index == MTU.tz_convert(np_day.index.tz)] if hasattr(np_day.index, "tz") else np_day.iloc[[18]]
    if row.empty:
        row = np_day.iloc[[18]]
    print("net positions at", MTU, ":\n", row.T.to_string())
    act = c.query_active_constraints(DAY)
    act.to_csv(RAW / "probe2_core_active_2023-01-17.csv")
    print("active constraints table:", act.shape, "columns:", list(act.columns)[:25])
    dom = pd.read_csv(RAW / "probe_core_presolved_2023-01-17T18.csv", index_col=0)
    ptdf = {c_.removeprefix("ptdf_"): c_ for c_ in dom.columns if c_.startswith("ptdf_")}
    npv = row.iloc[0]
    zones = {z: ("DE_LU" if z == "DE" else z) for z in ptdf}

    def flows(use_alegro=True, alegro_sign=1.0):
        f = np.zeros(len(dom))
        for z, col in ptdf.items():
            key = zones[z]
            if key not in npv.index or pd.isna(npv[key]):
                continue
            if z in ("ALBE", "ALDE"):
                if not use_alegro:
                    continue
                f += alegro_sign * dom[col].fillna(0).to_numpy() * float(npv[key])
            else:
                f += dom[col].fillna(0).to_numpy() * float(npv[key])
        return f

    act_ids = set()
    if "id_original" in act.columns and "mtu" in act.columns:
        a = act[pd.to_datetime(act["mtu"]) == MTU]
        act_ids = set(a["id_original"].astype(str))
        print(f"active constraints at {MTU}: {len(a)}")
    for label, kw in (("all hubs", {}), ("without ALEGrO hubs", {"use_alegro": False}),
                      ("ALEGrO hubs sign flipped", {"alegro_sign": -1.0})):
        slack = dom["ram"].to_numpy() - flows(**kw)
        is_act = dom["id_original"].astype(str).isin(act_ids).to_numpy()
        print(f"\n[{label}] slack = RAM - sum PTDF*NP: min {slack.min():.1f} MW, violations (< -1 MW) "
              f"{int((slack < -1).sum())}, binding (|slack| <= 5 MW) {int((np.abs(slack) <= 5).sum())}; "
              f"active ones: {int(is_act.sum())}, their slack {np.round(slack[is_act], 1).tolist()[:10]}")


def cwe_check():
    try:
        from jao.CWE import JaoUtilityToolCSVClient
    except Exception as e:
        print(f"\nCWE client import failed: {type(e).__name__}: {e}")
        return
    cwe = JaoUtilityToolCSVClient()
    for name, call in (("final_domain", lambda: cwe.query_final_flowbased_domain("2022-03-01")),
                       ("netpos", lambda: cwe.query_cwe_net_position("2022-03-01", "2022-03-01"))):
        try:
            df = call()
            df.to_csv(RAW / f"probe2_cwe_{name}_2022-03-01.csv")
            print(f"\nCWE {name}: {df.shape}, columns: {list(df.columns)[:40]}")
            print(df.head(3).T.to_string()[:3000])
        except Exception as e:
            print(f"\nCWE {name} failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    core_check()
    cwe_check()

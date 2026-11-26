"""Item 6, flow-based coupling: probe JAO's historical day-ahead flow-based domains before designing the model change.

    python scripts/probe_jao_fb.py

Needs `jao-py` (pip install jao-py==0.8.8; MIT; https://github.com/fboerman/jao-py). Reads, for ONE Core hour
(2023-01-17 18:00 Brussels) and ONE pre-Core CWE day (2022-03-01, deprecated JAO utility tool), the final
flow-based domain, and prints: number of constraints (all / presolved = non-redundant), the column names, the
zonal PTDF columns (bidding zones), RAM / Fmax / FRM if present, and one sample row. Saves the raw tables to
data/raw/jao/probe_*.csv. Writes nothing else; no API key needed (JAO limit: 100 requests per minute).
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "jao"


def show(name: str, df: pd.DataFrame) -> None:
    print(f"\n=== {name}: {len(df)} rows, {len(df.columns)} columns")
    print("columns:", list(df.columns))
    ptdf = [c for c in df.columns if "ptdf" in str(c).lower()]
    print("PTDF columns:", ptdf)
    for k in ("ram", "fmax", "frm", "presolved", "cnec", "contingency"):
        print(f"{k}:", [c for c in df.columns if k in str(c).lower()])
    if len(df):
        print("sample row:\n", df.iloc[0].to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"probe_{name}.csv")


def main():
    from jao import JaoPublicationToolPandasClient
    c = JaoPublicationToolPandasClient()
    mtu = pd.Timestamp("2023-01-17 18:00", tz="Europe/Brussels")
    show("core_all_2023-01-17T18", c.query_final_domain(mtu))
    show("core_presolved_2023-01-17T18", c.query_final_domain(mtu, presolved=True))
    try:
        from jao.CWE import JaoUtilityToolCSVClient
        cwe = JaoUtilityToolCSVClient()
        day = pd.Timestamp("2022-03-01", tz="Europe/Brussels")
        meth = [m for m in dir(cwe) if m.startswith("query")]
        print("\nCWE utility-tool client methods:", meth)
        if hasattr(cwe, "query_final_domain"):
            show("cwe_2022-03-01", cwe.query_final_domain(day))
    except Exception as e:                                 # deprecated tool: report, do not stop
        print(f"\nCWE (pre 9 June 2022) probe failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

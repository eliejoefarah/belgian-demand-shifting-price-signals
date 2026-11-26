"""Item 6: hourly maximum bilateral exchanges (MaxBex) of the day-ahead flow-based domain, per year, from JAO.

    python scripts/download_jao_maxbex.py YEAR        # 2022 or 2023

MaxBex = the largest exchange the flow-based domain allowed on one border in one direction in that hour
(a property of the grid that day, fixed before the market cleared). Core publication tool from business day
2022-06-09 (endpoint maxExchanges, 1 request per day); before that the deprecated CWE utility tool
(GetTradingDataForAPeriod with maxExchange=true, 1 request per month, parsed here DST-safely as in
download_jao_minmax_np.py). Writes data/raw/jao/maxbex_{YEAR}.csv: hourly UTC index, one column per direction
among the modelled zones, named like the model's links ("BE->FR", "FR->DE_LU", ...), MW, + `source` (core/cwe).
Prints the raw column names (Core and CWE) for checking. Skips if the file exists; writes atomically.
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "jao"
TZ = "Europe/Brussels"
CORE_START = pd.Timestamp("2022-06-09", tz=TZ)
ZONE = {"BE": "BE", "FR": "FR", "NL": "NL", "DE": "DE_LU", "DE_LU": "DE_LU", "ALBE": "ALBE", "ALDE": "ALDE"}


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Raw border columns (Core 'BE>FR', CWE 'Max_BE_to_FR') -> 'BE->FR' among the modelled zones."""
    out = {}
    for c in df.columns:
        name = re.sub(r"^MAX_(.+)_TO_(.+)$", r"\1>\2", str(c).upper())     # CWE: Max_BE_to_FR -> BE>FR
        m = re.match(r"^(ALBE|ALDE|DE_LU|BE|FR|NL|DE)[>_\-]?(ALBE|ALDE|DE_LU|BE|FR|NL|DE)$", name)
        if m and m.group(1) != m.group(2):
            out[f"{ZONE[m.group(1)]}->{ZONE[m.group(2)]}"] = pd.to_numeric(df[c], errors="coerce")
    return pd.DataFrame(out, index=df.index)


def core(year: int) -> pd.DataFrame:
    from jao import JaoPublicationToolPandasClient
    c = JaoPublicationToolPandasClient()
    start = max(pd.Timestamp(f"{year}-01-01", tz=TZ), CORE_START)
    days = pd.date_range(start, pd.Timestamp(f"{year}-12-31", tz=TZ), freq="D")
    parts, failed = [], []
    for i, d in enumerate(days):
        try:
            raw = c.query_maxbex(d)
            if i == 0:
                print("Core raw columns:", list(raw.columns))
            parts.append(normalise(raw))
        except Exception as e:
            failed.append((str(d.date()), f"{type(e).__name__}: {e}"))
        time.sleep(0.7)
        if (i + 1) % 30 == 0:
            print(f"  core {i + 1}/{len(days)} days", flush=True)
    if failed:
        print(f"Core days failed ({len(failed)}):", failed[:10])
    return pd.concat(parts).assign(source="core") if parts else pd.DataFrame()


def parse_cwe_xml(text: str) -> pd.DataFrame:
    """Generic parse of the utility tool's MaxExchanges XML: one record per hour, child tags = fields.
    Hour k of a business day (CalendarHour) = local midnight + (k-1) h in absolute time (DST-safe)."""
    from lxml import etree
    tree = etree.fromstring(text.encode())
    recs = [e for e in tree.iter() if etree.QName(e).localname == "MaxExchange"]
    rows = [{etree.QName(ch).localname: ch.text for ch in r} for r in recs]
    df = pd.DataFrame(rows)
    midnight = pd.to_datetime(df["Date"].str[:10]).dt.tz_localize(TZ)
    df.index = pd.DatetimeIndex(midnight.dt.tz_convert("UTC")) + pd.to_timedelta(df["CalendarHour"].astype(int) - 1, unit="h")
    return df.drop(columns=["Date", "CalendarHour"])


def cwe(year: int) -> pd.DataFrame:
    if year != 2022:
        return pd.DataFrame()
    import requests
    parts = []
    for m0 in pd.date_range("2022-01-01", "2022-06-01", freq="MS"):
        m1 = min(m0 + pd.offsets.MonthEnd(0), pd.Timestamp("2022-06-08"))
        url = ("https://utilitytool.jao.eu/WebServiceV2.asmx/GetTradingDataForAPeriod?"
               f"dateFrom={m0.strftime('%m-%d-%Y')}&dateTo={m1.strftime('%m-%d-%Y')}"
               "&maxExchange=true&netPosition=false&ptdf=false")
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        raw = parse_cwe_xml(r.text)
        if not parts:
            print("CWE raw columns:", list(raw.columns))
        parts.append(normalise(raw))
        time.sleep(1.0)
    df = pd.concat(parts).assign(source="cwe")
    print(f"CWE: {len(df)} hours over {df.index.tz_convert(TZ).normalize().nunique()} days (1 Jan-8 Jun 2022 = 159 days, 3,815 h incl. the 23-h DST day)")
    return df


def main():
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2023
    out = OUT / f"maxbex_{year}.csv"
    if out.exists():
        print(f"{out} exists: skipped")
        return
    df = pd.concat([cwe(year), core(year)])
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_csv(tmp)
    tmp.replace(out)
    print(f"saved {out}: {len(df)} hours, columns {list(df.columns)}")
    print(df.drop(columns="source").describe().round(0).to_string())


if __name__ == "__main__":
    main()

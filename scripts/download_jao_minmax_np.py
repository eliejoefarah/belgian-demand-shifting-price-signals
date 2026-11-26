"""Item 6: hourly min / max net positions of the day-ahead flow-based domain, per year, from JAO.

    python scripts/download_jao_minmax_np.py YEAR        # 2022 or 2023

Core publication tool (business days from 2022-06-09; endpoint maxNetPos, one request per day) and, before that,
the deprecated CWE utility tool (GetTradingDataForAPeriod, netPosition, one request per month). Needs jao-py
0.8.8 (+ suds-community, lxml for CWE). Writes data/raw/jao/minmax_np_{YEAR}.csv: hourly UTC index, columns
min_<zone>, max_<zone> (MW, + = export) for BE, FR, NL, DE_LU, ALBE, ALDE where published, and `source`
(core / cwe). Skips if the file exists (delete it to re-download); writes atomically; stays under JAO's
100 requests per minute. Prints the raw column names of the first Core day and of the CWE block for checking.
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "jao"
TZ = "Europe/Brussels"
CORE_START = pd.Timestamp("2022-06-09", tz=TZ)
ZONES = ("BE", "FR", "NL", "DE_LU", "ALBE", "ALDE")


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Raw min/max columns (e.g. minBE, MaxDE, hub_max_DE) -> min_<zone> / max_<zone>."""
    out = {}
    for c in df.columns:
        m = re.match(r"(?i)^(?:hub_)?(min|max)_?(.+)$", str(c))
        if not m:
            continue
        kind, zone = m.group(1).lower(), m.group(2).upper()
        zone = {"DE": "DE_LU"}.get(zone, zone)
        if zone in ZONES:
            out[f"{kind}_{zone}"] = pd.to_numeric(df[c], errors="coerce")
    return pd.DataFrame(out, index=df.index)


def core(year: int) -> pd.DataFrame:
    from jao import JaoPublicationToolPandasClient
    c = JaoPublicationToolPandasClient()
    start = max(pd.Timestamp(f"{year}-01-01", tz=TZ), CORE_START)
    days = pd.date_range(start, pd.Timestamp(f"{year}-12-31", tz=TZ), freq="D")
    parts, failed = [], []
    for i, d in enumerate(days):
        try:
            raw = c.query_minmax_np(d)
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


CWE_COLS = ['MinAT', 'MaxAT', 'MinNL', 'MaxNL', 'MinBE', 'MaxBE', 'MinDE', 'MaxDE', 'MinFR', 'MaxFR',
            'MinALBE', 'MaxALBE', 'MinALDE', 'MaxALDE']


def parse_cwe_xml(text: str) -> pd.DataFrame:
    """jao-py's CWE parser builds hour-1 on a naive date and fails on DST days (its own TODO). Here: hour k of a
    business day (CalendarHour 1..23/24/25) = local midnight + (k-1) h in absolute time, so 23/25-hour days are right."""
    from lxml import etree
    ns = {"ns": "http://tempuri.org/"}
    tree = etree.fromstring(text.encode())
    base = "ns:MaxNetPositions/ns:MaxNetPosition"
    dates = tree.xpath(f"{base}/ns:Date/node()", namespaces=ns)
    hours = tree.xpath(f"{base}/ns:CalendarHour/node()", namespaces=ns)
    data = {col: tree.xpath(f"{base}/ns:{col}/node()", namespaces=ns) for col in CWE_COLS}
    df = pd.DataFrame(data).astype(float)
    midnight = pd.to_datetime([d[:10] for d in dates]).tz_localize(TZ)
    utc = midnight.tz_convert("UTC") + pd.to_timedelta(pd.Series(hours).astype(int).to_numpy() - 1, unit="h")
    df.index = utc
    return df


def cwe(year: int) -> pd.DataFrame:
    if year != 2022:
        return pd.DataFrame()
    import requests
    parts = []
    for m0 in pd.date_range("2022-01-01", "2022-06-01", freq="MS"):
        m1 = min(m0 + pd.offsets.MonthEnd(0), pd.Timestamp("2022-06-08"))
        url = ("https://utilitytool.jao.eu/WebServiceV2.asmx/GetTradingDataForAPeriod?"
               f"dateFrom={m0.strftime('%m-%d-%Y')}&dateTo={m1.strftime('%m-%d-%Y')}"
               "&maxExchange=false&netPosition=true&ptdf=false")      # same request as jao-py query_cwe_minmax_NP
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        raw = parse_cwe_xml(r.text)
        if not parts:
            print("CWE raw columns:", list(raw.columns))
        parts.append(normalise(raw))
        time.sleep(1.0)
    df = pd.concat(parts).assign(source="cwe")
    n_days = df.index.tz_convert(TZ).normalize().nunique()
    print(f"CWE: {len(df)} hours over {n_days} days (1 Jan-8 Jun 2022 = 159 days, 3,815 h incl. the 23-h DST day)")
    return df


def main():
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2023
    out = OUT / f"minmax_np_{year}.csv"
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
    print(df.describe().round(0).to_string())


if __name__ == "__main__":
    main()

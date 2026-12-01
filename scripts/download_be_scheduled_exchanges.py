"""BE scheduled commercial exchanges per border and direction + BE day-ahead net position (ENTSO-E).

    python scripts/download_be_scheduled_exchanges.py [FIRST_YEAR] [LAST_YEAR] [--dayahead-only]   (default 2022 2023)

30 Nov: used for the day-ahead anchored MEF (temp_phase3_log.md, plan A3): the anchor must be the day-ahead market
coupling result (SDAC, published ~12:57 D-1, before the 14:00 D-1 cutoff), not Elia's ods020 nominations (cross-border
nomination deadline 14:30 D-1).
- ENTSO-E 12.1.F scheduled commercial exchanges, BE <-> FR, NL, DE_LU, GB, both directions, two versions:
  dayahead = result of the day-ahead market coupling; total = all timeframes incl. intraday (after the fact).
  -> data/entsoe_be_{YEAR}_scheduled_{dayahead,total}.csv, one column per direction "BE->FR", "FR->BE", ..., MW.
- ENTSO-E day-ahead net position of BE (12.1.E, implicit allocation result, + = export)
  -> data/entsoe_be_{YEAR}_net_position_dayahead.csv.
Index UTC. Queried month by month with retries and back-off (whole-year queries timed out with HTTP 599 on 30 Nov).
Skips files that exist, writes atomically, keeps going on failures (exit 1, lists them; a rerun retries only the
missing files). Run from the repo root (relative paths, entsoe_tokens.json).
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient

args = [a for a in sys.argv[1:] if not a.startswith("--")]
FIRST, LAST = (int(args[0]), int(args[1])) if len(args) == 2 else (2022, 2023)
DA_ONLY = "--dayahead-only" in sys.argv
NEIGHBOURS = ("FR", "NL", "DE_LU", "GB")
RETRIES, BACKOFF_S = 4, 30
client = EntsoePandasClient(api_key=json.load(open("entsoe_tokens.json"))["api_key"], timeout=180)
failed = []


def monthly(query, year: int, what: str) -> pd.Series | None:
    """Concatenate a query over the 12 Brussels months of `year`; None if any month fails after retries."""
    parts = []
    for m in range(1, 13):
        start = pd.Timestamp(f"{year}-{m:02d}-01", tz="Europe/Brussels")
        end = start + pd.offsets.MonthBegin(1)
        for attempt in range(1, RETRIES + 1):
            try:
                parts.append(query(start, end))
                break
            except Exception as e:  # noqa: BLE001  (network errors, 5xx, NoMatchingDataError)
                if "NoMatchingData" in type(e).__name__:
                    print(f"  {what} {year}-{m:02d}: no data")
                    break
                print(f"  {what} {year}-{m:02d} attempt {attempt}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                if attempt == RETRIES:
                    return None
                time.sleep(BACKOFF_S * attempt)
    if not parts:
        return None
    s = pd.concat(parts)
    s = s[~s.index.duplicated()].sort_index()
    return s.tz_convert("UTC")


def save(df: pd.DataFrame, out: Path) -> None:
    tmp = out.with_suffix(".csv.partial")
    df.to_csv(tmp)
    tmp.replace(out)
    print(f"saved {out} ({len(df)} rows, columns {list(df.columns)})", flush=True)


for year in range(FIRST, LAST + 1):
    out = Path(f"data/entsoe_be_{year}_net_position_dayahead.csv")
    if out.exists():
        print(f"skip {out} (exists)")
    else:
        print(f"downloading BE day-ahead net position {year} ...", flush=True)
        s = monthly(lambda a, b: client.query_net_position("BE", start=a, end=b, dayahead=True), year, "net position")
        if s is None:
            failed.append(f"net position {year}")
        else:
            save(s.rename("BE").to_frame(), out)
    for version, dayahead in (("dayahead", True),) if DA_ONLY else (("dayahead", True), ("total", False)):
        out = Path(f"data/entsoe_be_{year}_scheduled_{version}.csv")
        if out.exists():
            print(f"skip {out} (exists)")
            continue
        cols = {}
        for x in NEIGHBOURS:
            for a, b in (("BE", x), (x, "BE")):
                print(f"downloading {version} {a}->{b} {year} ...", flush=True)
                s = monthly(lambda s0, s1, a=a, b=b: client.query_scheduled_exchanges(a, b, start=s0, end=s1,
                                                                                       dayahead=dayahead),
                            year, f"{version} {a}->{b}")
                if s is None:
                    failed.append(f"{version} {a}->{b} {year}")
                else:
                    cols[f"{a}->{b}"] = s
        if cols:
            save(pd.DataFrame(cols).sort_index(), out)
if failed:
    print("failed:", ", ".join(failed))
    sys.exit(1)

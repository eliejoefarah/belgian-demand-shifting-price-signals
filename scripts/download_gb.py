"""Download the GB inputs for one year from UK sources (PLAN.md Phase 3 (c), WP1).

GB stopped reporting to ENTSO-E after Brexit (temp_phase3_log.md 5.67), so:

    python scripts/download_gb.py 2022
    python scripts/download_gb.py 2023

Elexon BMRS Insights API (data.elexon.co.uk/bmrs/api/v1, free, no key), saved raw under
data/raw/gb/:
- FUELHH: half-hourly generation by fuel type (transmission-metered units) incl. one
  column per interconnector (INTNEM = Nemo, INTFR = IFA, ...; + = import into GB).
  One streamed call per year: elexon_fuelhh_{year}.json. Settlement days from 31 Dec of
  the year before to 1 Jan of the year after, so the Brussels-time year is covered.
- MID: market index data (APXMIDP price and volume, half-hourly, GBP/MWh), the GB price
  for validation. 7-day windows: elexon_mid_{year}.csv.
- REMIT: unavailability notices (GB outage source; fields as ENTSO-E 15.1 incl. the
  outage profile and all revisions). Queried by PUBLISH time, one day per call, from
  1 Jan of the year before to the end of the year (planned outages are announced months
  ahead); one JSONL file per publish month, shared between years:
  elexon_remit/remit_published_YYYY-MM.jsonl. The model keeps the latest revision per
  mrid and the notices whose event overlaps the year.

NESO data portal, Historic Demand Data (NESO Open Data Licence): demanddata_{year}.csv
(ND, TSD, embedded wind/solar generation and capacity, pumping, per-link flows).

Existing files are skipped, writes are atomic, every file is recorded in
data/raw/MANIFEST.jsonl, failures are listed at the end (exit 1; re-run retries only those).
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download_utils import Failures, fetch, get, not_html, record, save_df_atomic, write_atomic  # noqa: E402

BMRS = "https://data.elexon.co.uk/bmrs/api/v1"
OUT = Path("data/raw/gb")
# NESO Historic Demand Data, one resource per year (URLs checked 15 Nov 2026,
# temp_phase3_log.md 5.67; they redirect, requests follows the redirect).
NESO_DEMAND = {
    2022: "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/"
          "bb44a1b5-75b1-4db2-8491-257f23385006/download/demanddata_2022.csv",
    2023: "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/"
          "bf5ab335-9b40-4ea4-b93a-ab4af7bce003/download/demanddata_2023.csv",
}


def fuelhh(year):
    params = {"settlementDateFrom": f"{year - 1}-12-31", "settlementDateTo": f"{year + 1}-01-01"}
    out = OUT / f"elexon_fuelhh_{year}.json"

    def check(content):
        rows = json.loads(content)
        rows = rows["data"] if isinstance(rows, dict) else rows
        if len(rows) < 300_000:  # ~17,600 half-hours x ~18 fuel types
            raise ValueError(f"only {len(rows)} rows, expected > 300,000 (truncated?)")

    fetch(f"{BMRS}/datasets/FUELHH/stream", out, params=params, check=check, timeout=600)


def windowed(url, params_for, start, end, step):
    """Call `url` for consecutive [a, b) windows; halve a window on HTTP 400 (range too
    long). Returns the concatenated `data` rows and the list of request URLs."""
    rows, a = [], start
    while a < end:
        b = min(a + step, end)
        try:
            r = get(url, params=params_for(a, b))
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code == 400 and (b - a) > pd.Timedelta(hours=1):
                step = (b - a) / 2
                print(f"  HTTP 400 for {a}..{b}, retrying with {step} windows")
                continue
            raise
        js = r.json()
        rows.extend(js["data"] if isinstance(js, dict) else js)
        a = b
        time.sleep(0.2)  # Elexon fair use
    return rows


def mid(year):
    out = OUT / f"elexon_mid_{year}.csv"
    if out.exists():
        print(f"skip {out} (exists; delete it to re-download)")
        return
    print(f"downloading MID {year} ...", flush=True)
    start = pd.Timestamp(f"{year - 1}-12-31", tz="UTC")
    end = pd.Timestamp(f"{year + 1}-01-02", tz="UTC")
    fmt = "%Y-%m-%dT%H:%MZ"
    rows = windowed(f"{BMRS}/datasets/MID",
                    lambda a, b: {"from": a.strftime(fmt), "to": b.strftime(fmt), "format": "json"},
                    start, end, pd.Timedelta(days=7))
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("no MID rows")
    df = df.drop_duplicates(["startTime", "dataProvider"]).sort_values(["startTime", "dataProvider"])
    save_df_atomic(out, df, index=False)
    record(out, f"{BMRS}/datasets/MID?from=..&to=..&format=json (7-day windows)")
    print(f"saved {out} ({len(df)} rows)")


def remit_month(month):
    """All REMIT messages published in `month` (pd.Period), raw JSONL."""
    out = OUT / "elexon_remit" / f"remit_published_{month}.jsonl"
    if out.exists():
        print(f"skip {out} (exists; delete it to re-download)")
        return
    print(f"downloading REMIT published {month} ...", flush=True)
    start = month.start_time.tz_localize("UTC")
    end = (month + 1).start_time.tz_localize("UTC")
    fmt = "%Y-%m-%dT%H:%MZ"
    rows = windowed(f"{BMRS}/datasets/REMIT",
                    lambda a, b: {"publishDateTimeFrom": a.strftime(fmt),
                                  "publishDateTimeTo": b.strftime(fmt), "format": "json"},
                    start, end, pd.Timedelta(days=1))
    write_atomic(out, "".join(json.dumps(r) + "\n" for r in rows))
    record(out, f"{BMRS}/datasets/REMIT?publishDateTimeFrom=..&publishDateTimeTo=.. (1-day windows)")
    print(f"saved {out} ({len(rows)} messages)")


def main(year):
    failures = Failures()
    failures.run("fuelhh", lambda: fuelhh(year))
    failures.run("mid", lambda: mid(year))
    for month in pd.period_range(f"{year - 1}-01", f"{year}-12", freq="M"):
        failures.run(f"remit_{month}", lambda m=month: remit_month(m))
    if year in NESO_DEMAND:
        failures.run("neso_demand", lambda: fetch(
            NESO_DEMAND[year], OUT / f"neso_demanddata_{year}.csv", check=not_html,
            note="NESO Historic Demand Data, NESO Open Data Licence"))
    else:
        failures.items.append(f"neso_demand (no URL for {year}; add it to NESO_DEMAND)")
    failures.exit()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(int(sys.argv[1]))

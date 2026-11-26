"""GB day-ahead forecasts with publication times (item 5, PyPSA forecast setup, 25 Nov).

Run from the repo root:

    python scripts/download_gb_forecasts.py 2022
    python scripts/download_gb_forecasts.py 2023

GB data keep every forecast run with its publish time, so the 14:00 Brussels D-1 cutoff can be applied strictly
(temp_phase3_log.md, item 5 step 2). Saved under data/raw/gb/:
- elexon_ndf_published_{year}.csv: Elexon NDF (national demand forecast), every run published between 00:00 and
  14:00 Brussels on D-1, for each delivery day D of the Brussels year (+ 1 day each side). One call per day.
  Columns: publishTime, startTime, settlementDate, settlementPeriod, demand.
- elexon_windfor_published_{year}.csv: Elexon WINDFOR (transmission-metered wind), same windows.
  Columns: publishTime, startTime, generation.
- neso_embedded_archive_{year}.csv: NESO embedded solar + wind forecast archive (every hourly run kept,
  column Forecast_Datetime; ~0.5 GB per year).
- neso_archive_1dayahead.csv: NESO historic day-ahead demand forecasts (FORECAST_TIMESTAMP; cardinal points),
  fallback for days without an NDF run before the cutoff. Shared between years.
Existing files are skipped, writes are atomic, every file is recorded in data/raw/MANIFEST.jsonl, failures are
listed at the end (exit 1; re-run retries only those).
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download_utils import Failures, fetch, get, not_html, record, save_df_atomic  # noqa: E402

BMRS = "https://data.elexon.co.uk/bmrs/api/v1/datasets"
OUT = Path("data/raw/gb")
TZ = "Europe/Brussels"
NESO = "https://api.neso.energy/dataset"
# URLs from the NESO CKAN catalogue (package_show, checked 25 Nov 2026)
NESO_EMBEDDED = {
    2022: f"{NESO}/91c0c70e-0ef5-4116-b6fa-7ad084b5e0e8/resource/07b0b42c-5152-4fc5-bcd1-e10ec8ec07de/download/embedded_archive_2022.csv",
    2023: f"{NESO}/91c0c70e-0ef5-4116-b6fa-7ad084b5e0e8/resource/26c9ef64-ce43-4e22-b984-ef013636aacb/download/embedded_archive_2023.csv",
}
NESO_1DA = f"{NESO}/8fbc8a09-06af-4c90-886f-d3025d38a349/resource/9847e7bb-986e-49be-8138-717b25933fbb/download/archive_1dayahead.csv"
FIELDS = {"NDF": ["publishTime", "startTime", "settlementDate", "settlementPeriod", "demand"],
          "WINDFOR": ["publishTime", "startTime", "generation"]}


def windows(year: int):
    """(delivery day D, publish window start, cutoff) in UTC, for D over the Brussels year +- 1 day."""
    for d in pd.date_range(f"{year - 1}-12-31", f"{year + 1}-01-01", freq="D", tz=TZ):
        d1 = d - pd.Timedelta(days=1)
        yield d, d1.tz_convert("UTC"), (d1 + pd.Timedelta(hours=14)).tz_convert("UTC")   # 00:00-14:00 Brussels D-1


def elexon_published(dataset: str, year: int) -> pd.DataFrame:
    rows, n = [], 0
    for _, a, b in windows(year):
        r = get(f"{BMRS}/{dataset}", params={"publishDateTimeFrom": a.strftime("%Y-%m-%dT%H:%MZ"),
                                             "publishDateTimeTo": b.strftime("%Y-%m-%dT%H:%MZ"), "format": "json"})
        data = r.json()
        rows += [{k: x.get(k) for k in FIELDS[dataset]} for x in data.get("data", data)]
        n += 1
        if n % 30 == 0:
            print(f"  {dataset} {year}: {n} days", flush=True)
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=FIELDS[dataset]).drop_duplicates()
    return df.sort_values(["publishTime", "startTime"]).reset_index(drop=True)


def main(year: int):
    OUT.mkdir(parents=True, exist_ok=True)
    failures = Failures()
    for ds in ("NDF", "WINDFOR"):
        out = OUT / f"elexon_{ds.lower()}_published_{year}.csv"
        if out.exists():
            print(f"skip {out} (exists; delete it to re-download)")
            continue

        def job(ds=ds, out=out):
            print(f"downloading Elexon {ds} {year} (one call per day) ...", flush=True)
            df = elexon_published(ds, year)
            save_df_atomic(out, df, index=False)
            record(out, f"{BMRS}/{ds}", f"publish windows 00:00-14:00 Brussels D-1, {year}")
            print(f"saved {out} ({len(df)} rows, {df['publishTime'].nunique()} runs)")

        failures.run(f"elexon_{ds}", job)
    failures.run("neso_embedded", lambda: fetch(NESO_EMBEDDED[year], OUT / f"neso_embedded_archive_{year}.csv",
                                                note="NESO embedded wind+solar forecast archive", check=not_html,
                                                timeout=600))
    failures.run("neso_1dayahead", lambda: fetch(NESO_1DA, OUT / "neso_archive_1dayahead.csv",
                                                 note="NESO historic day-ahead demand forecasts", check=not_html))
    failures.exit()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/download_gb_forecasts.py YEAR")
    main(int(sys.argv[1]))

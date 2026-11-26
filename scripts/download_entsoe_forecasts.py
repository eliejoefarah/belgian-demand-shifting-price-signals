"""Day-ahead load and wind/solar forecasts of a neighbouring zone (item 5, PyPSA forecast setup, 25 Nov).

Run from the repo root (paths are relative):

    python scripts/download_entsoe_forecasts.py FR 2022
    python scripts/download_entsoe_forecasts.py NL 2023
    python scripts/download_entsoe_forecasts.py DE_LU 2022

Per zone and year (Brussels calendar year), process type A01 (day ahead):
- data/entsoe_{zone}_{year}_load_forecast_dayahead.csv        (6.1.B, MW)
- data/entsoe_{zone}_{year}_wind_solar_forecast_dayahead.csv  (14.1.D, MW per type: Solar, Wind Onshore,
  Wind Offshore where published)
Publication time (temp_phase3_log.md, item 5 step 2): the load value is due ~10:00 D-1 but may be a later update
(the API keeps only the stored version); the wind/solar value is by definition the 18:00 D-1 forecast (DDD v3r4
14.1.D). Used as "up to 18:00 information" with the bound measured on BE (later forecast 1-4 % more accurate).
GB is not on ENTSO-E (download_gb_forecasts.py); BE uses the Elia files (Phase 4).

Existing files are skipped, writes are atomic, failures are listed at the end (exit 1; re-run retries only those).
"""

import json
import sys
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download_utils import Failures, save_df_atomic  # noqa: E402

ZONES = ("FR", "NL", "DE_LU")


def main(zone, year):
    if zone not in ZONES:
        sys.exit(f"zone must be one of {ZONES} (GB: download_gb_forecasts.py; BE: Elia files)")
    with Path("entsoe_tokens.json").open("r", encoding="utf-8") as f:
        client = EntsoePandasClient(api_key=json.load(f)["api_key"])
    start = pd.Timestamp(f"{year}-01-01", tz="Europe/Brussels")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="Europe/Brussels")
    queries = {
        "load_forecast_dayahead": lambda: client.query_load_forecast(zone, start=start, end=end, process_type="A01"),
        "wind_solar_forecast_dayahead": lambda: client.query_wind_and_solar_forecast(
            zone, start=start, end=end, psr_type=None, process_type="A01"),
    }
    failures = Failures()
    for name, query in queries.items():
        out = Path(f"data/entsoe_{zone.lower()}_{year}_{name}.csv")
        if out.exists():
            print(f"skip {out} (exists; delete it to re-download)")
            continue

        def job(out=out, name=name, query=query):
            print(f"downloading {zone} {year} {name} ...", flush=True)
            data = query()
            if isinstance(data, pd.Series):
                data = data.rename(name).to_frame()
            save_df_atomic(out, data)
            print(f"saved {out} ({len(data)} rows, columns {list(data.columns)})")

        failures.run(name, job)
    failures.exit()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python scripts/download_entsoe_forecasts.py ZONE YEAR")
    main(sys.argv[1], int(sys.argv[2]))

"""BE physical cross-border flows for many years (Julian 30 Nov, point 1: is there a stable BE import limit?).

    python scripts/download_be_flows_history.py [FIRST_YEAR] [LAST_YEAR]     (default 2015 2025)

Same queries and file names as scripts/download_entsoe_generation.py ("imports", "exports"):
data/entsoe_be_{YEAR}_{imports,exports}.csv, MW per neighbour + sum, index in Brussels time. Skips files that
exist (the 2022-23 files are kept as they are), writes atomically, keeps going if a query fails (exit 1, lists
the failures). Run from the repo root (relative paths, entsoe_tokens.json).
"""
import json
import sys
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient

FIRST, LAST = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (2015, 2025)
client = EntsoePandasClient(api_key=json.load(open("entsoe_tokens.json"))["api_key"])
Path("data").mkdir(parents=True, exist_ok=True)
failed = []
for year in range(FIRST, LAST + 1):
    start = pd.Timestamp(f"{year}-01-01", tz="Europe/Brussels")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="Europe/Brussels")
    for name, export in (("imports", False), ("exports", True)):
        out = Path(f"data/entsoe_be_{year}_{name}.csv")
        if out.exists():
            print(f"skip {out} (exists)")
            continue
        print(f"downloading {name} {year} ...", flush=True)
        try:
            data = client.query_physical_crossborder_allborders("BE", start=start, end=end, export=export)
        except Exception as e:  # one failing year should not block the others
            print(f"FAILED {name} {year}: {type(e).__name__}: {e}")
            failed.append(f"{name} {year}")
            continue
        tmp = out.with_suffix(".csv.partial")
        data.to_csv(tmp)
        tmp.replace(out)
        print(f"saved {out} ({len(data)} rows)")
if failed:
    print("failed:", ", ".join(failed))
    sys.exit(1)

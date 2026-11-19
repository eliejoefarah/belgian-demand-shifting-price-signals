"""Download ENTSO-E data for one neighbouring zone and year (PLAN.md Phase 3 (c), WP1).

Run from the repo root (paths are relative):

    python scripts/download_entsoe_neighbours.py FR 2022
    python scripts/download_entsoe_neighbours.py NL 2023
    python scripts/download_entsoe_neighbours.py DE_LU 2022

Zones: FR, NL, DE_LU. BE has its own script (download_entsoe_generation.py). GB is not on
ENTSO-E after Brexit (temp_phase3_log.md 5.67): see download_gb.py.

Per zone: data/entsoe_{zone}_{year}_{name}.csv for generation per type, load, installed
capacity per type, day-ahead prices and unavailability of generation units (all revisions
and statuses, raw, as for BE).

Physical flows: one file per border AND direction, data/entsoe_flows/{year}_{from}_{to}.csv,
queried separately (the one-call "allborders" query silently dropped FR-CH and FR-IT_NORD
in a probe, temp_phase3_log.md 5.68 item 5). A border shared by two zones (e.g. FR-DE_LU)
is downloaded once and skipped for the second zone.

Calendar year in Brussels time (= Paris/Amsterdam/Berlin), as for BE. Existing files are
skipped, writes are atomic, failures are listed at the end (exit 1; re-run retries only
those).
"""

import json
import sys
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download_utils import Failures, save_df_atomic  # noqa: E402

# Neighbours = entsoe-py NEIGHBOURS minus the pre-Oct-2018 DE_AT_LU zone and FR's
# IT_NORD_FR sub-border (temp_phase3_log.md 5.67 item 3).
NEIGHBOURS = {
    "FR": ["BE", "CH", "DE_LU", "ES", "GB", "IT_NORD"],
    "NL": ["BE", "DE_LU", "GB", "NO_2", "DK_1"],
    "DE_LU": ["AT", "BE", "CH", "CZ", "DK_1", "DK_2", "FR", "NO_2", "NL", "PL", "SE_4"],
}


def main(zone, year):
    if zone not in NEIGHBOURS:
        sys.exit(f"zone must be one of {sorted(NEIGHBOURS)} (BE: download_entsoe_generation.py, "
                 "GB: download_gb.py)")
    with Path("entsoe_tokens.json").open("r", encoding="utf-8") as f:
        client = EntsoePandasClient(api_key=json.load(f)["api_key"])
    start = pd.Timestamp(f"{year}-01-01", tz="Europe/Brussels")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="Europe/Brussels")

    queries = {
        "generation": lambda: client.query_generation(zone, start=start, end=end, psr_type=None),
        "load": lambda: client.query_load(zone, start=start, end=end),
        "installed_capacity_per_type": lambda: client.query_installed_generation_capacity(
            zone, start=start, end=end, psr_type=None),
        "day_ahead_prices": lambda: client.query_day_ahead_prices(zone, start=start, end=end),
        # 15.1.A-D, raw with all revisions/statuses; the model keeps the latest revision
        # per mrid and drops cancelled/withdrawn ones (as for BE).
        "unavailability": lambda: client.query_unavailability_of_generation_units(
            zone, start=start, end=end),
    }
    for nb in NEIGHBOURS[zone]:
        for a, b in ((zone, nb), (nb, zone)):
            queries[f"flow_{a}_{b}"] = (
                lambda a=a, b=b: client.query_crossborder_flows(a, b, start=start, end=end))

    failures = Failures()
    zone_tag = zone.lower()
    for name, query in queries.items():
        if name.startswith("flow_"):
            a, b = _split_flow(name)
            out = Path(f"data/entsoe_flows/{year}_{a}_{b}.csv")
        else:
            out = Path(f"data/entsoe_{zone_tag}_{year}_{name}.csv")
        if out.exists():
            print(f"skip {out} (exists; delete it to re-download)")
            continue

        def job(out=out, name=name, query=query):
            print(f"downloading {zone} {year} {name} ...", flush=True)
            data = query()
            if isinstance(data, pd.Series):
                data = data.rename(name).to_frame()
            save_df_atomic(out, data)
            print(f"saved {out} ({len(data)} rows)")

        failures.run(name, job)
    failures.exit()


def _split_flow(name):
    """'flow_DE_LU_FR' -> ('DE_LU', 'FR'); zone codes may contain '_'."""
    rest = name[len("flow_"):]
    codes = sorted({z for v in NEIGHBOURS.values() for z in v} | set(NEIGHBOURS), key=len,
                   reverse=True)
    for c in codes:
        if rest.startswith(c + "_") and rest[len(c) + 1:] in codes:
            return c, rest[len(c) + 1:]
    raise ValueError(f"cannot split flow name {name!r}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1].upper(), int(sys.argv[2]))

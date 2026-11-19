"""Do the reference full-Europe PyPSA-Eur backcast (OET) get Belgium's cross-border exchanges right?
Applies our G2 flow tests (price_signals.pypsa_validation.flow_sign) to THEIR model output vs THEIR
ENTSO-E scheduled exchanges, for 2022 and 2023 (temp_phase3_log.md, 18 Nov).

    python scripts/check_oet_backcast_be_flows.py

1. Downloads the dashboard data release of github.com/open-energy-transition/pypsa-eur-backcast
   (dashboard-cache.tar.gz, ~50-120 MB) to data/raw/oet_backcast/ (skipped if present; recorded in
   data/raw/MANIFEST.jsonl). It is untrusted input: only the flows.parquet and manifest.json of the
   2022/2023 runs are extracted, with tarfile's "data" filter (no links, no absolute paths).
2. Their Trade page (dashboard/views/flows.py) reads flows.parquet with top-level columns
   "model" / "scheduled" / "ntc" and border columns "A->B" in MW. The script prints the columns it
   finds and stops with a clear message if the layout differs.
3. Per Belgian border and in total: annual net export (TWh, BE export > 0), model vs scheduled;
   % of hours with the scheduled sign; annual net in the scheduled direction (G2 rule: > 50 % and
   same direction). -> results/phase3/oet_backcast_be_flows.csv

Caveat: "scheduled" = commercial day-ahead exchanges, not the physical flows our own G2 test uses.
"""
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download_utils import fetch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from price_signals.pypsa_validation import FLOW_SIGN_MIN, flow_sign  # noqa: E402

URL = ("https://github.com/open-energy-transition/pypsa-eur-backcast/releases/download/"
       "dashboard-data/dashboard-cache.tar.gz")
RAW = ROOT / "data" / "raw" / "oet_backcast"
OUT = ROOT / "results" / "phase3" / "oet_backcast_be_flows.csv"
RUNS = {2022: "backcast-2022", 2023: "backcast-2023"}
WANTED = ("flows.parquet", "manifest.json")


def extract(archive: Path) -> dict[int, Path]:
    found = {}
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            parts = Path(m.name).parts
            for year, run in RUNS.items():
                if run in parts and parts[-1] in WANTED and m.isfile():
                    target = RAW / run
                    target.mkdir(parents=True, exist_ok=True)
                    m.name = parts[-1]
                    tar.extract(m, target, filter="data")
                    if parts[-1] == "flows.parquet":
                        found[year] = target / "flows.parquet"
    return found


def be_net(frame: pd.DataFrame) -> pd.DataFrame:
    """Signed BE net export per neighbour (MW, BE -> X positive) from 'A->B' border columns."""
    out = {}
    for col in frame.columns:
        name = col[-1] if isinstance(col, tuple) else col
        if "->" not in str(name):
            continue
        a, b = (s.strip() for s in str(name).split("->", 1))
        if a == "BE":
            out[b] = out.get(b, 0) + frame[col]
        elif b == "BE":
            out[a] = out.get(a, 0) - frame[col]
    return pd.DataFrame(out)


def main():
    archive = fetch(URL, RAW / "dashboard-cache.tar.gz", note="OET pypsa-eur-backcast dashboard-data release")
    paths = extract(archive)
    rows = []
    for year in RUNS:
        if year not in paths:
            print(f"{year}: no {RUNS[year]}/flows.parquet in the archive (years present may differ)")
            continue
        f = pd.read_parquet(paths[year])
        print(f"{year}: {f.shape[0]} rows; column levels: "
              f"{list(f.columns.get_level_values(0).unique()) if isinstance(f.columns, pd.MultiIndex) else 'flat'}")
        if not isinstance(f.columns, pd.MultiIndex) or not {"model", "scheduled"} <= set(f.columns.get_level_values(0)):
            print("  unexpected layout; columns:", list(f.columns)[:20])
            continue
        model, sched = be_net(f["model"]), be_net(f["scheduled"])
        if model.empty:
            print("  no border column with BE found; sample:", list(f["model"].columns)[:20])
            continue
        borders = [c for c in model.columns if c in sched.columns]
        model["total"] = model[borders].sum(axis=1)
        sched["total"] = sched[borders].sum(axis=1)
        for nb in model.columns:
            if nb not in sched:
                continue
            ok = model[nb].notna() & sched[nb].notna()
            pct, same = flow_sign(model[nb][ok], sched[nb][ok])
            rows.append({"year": year, "border": f"BE-{nb}" if nb != "total" else "BE total",
                         "net_export_model_twh": model[nb][ok].sum() / 1e6,
                         "net_export_scheduled_twh": sched[nb][ok].sum() / 1e6,
                         "sign_pct_hours": pct, "annual_direction_ok": same,
                         "g2_flow_pass": bool(pct > FLOW_SIGN_MIN and same), "hours": int(ok.sum())})
    if rows:
        t = pd.DataFrame(rows)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT, index=False)
        with pd.option_context("display.width", 160):
            print(t.round(2).to_string(index=False))
        print(f"saved {OUT}")


if __name__ == "__main__":
    main()

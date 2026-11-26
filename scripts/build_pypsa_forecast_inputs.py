"""Item 5: build the day-ahead (14:00 D-1) PyPSA inputs for one year from local files only.

    python scripts/build_pypsa_forecast_inputs.py YEAR

Needs the backcast inputs (scripts/build_pypsa_inputs.py YEAR) and the forecast downloads
(download_entsoe_forecasts.py, download_gb_forecasts.py). Writes data/pypsa_inputs_forecast/{YEAR}/*.csv and
results/phase3/pypsa_forecast_inputs_check_{YEAR}.csv (forecast errors per component, fallbacks, lag errors).
Design: price_signals/pypsa_forecast_inputs.py, temp_phase3_log.md "Item 5 ... Step 2".
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from price_signals import pypsa_forecast_inputs as pf  # noqa: E402


def main(year: int):
    out = pf.build_forecast_year(year)
    d = pf.OUT / str(year)
    d.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        if name == "checks":
            continue
        tmp = d / f"{name}.csv.tmp"
        df.to_csv(tmp, index=name != "tranches")
        tmp.replace(d / f"{name}.csv")
    chk = Path("results/phase3") / f"pypsa_forecast_inputs_check_{year}.csv"
    out["checks"].to_csv(chk, index=False)
    print(out["checks"].to_string(max_rows=200))
    print(f"\nsaved {d}/ and {chk}")


if __name__ == "__main__":
    main(int(sys.argv[1]))

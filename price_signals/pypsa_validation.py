"""
WP5 validation metrics of the 5-zone PyPSA model and the gate G2 rule (PLAN.md Phase 3
option (c); thresholds frozen 17 Nov, temp_phase3_log.md 5.94-5.95).

G2 tests (PLAN validations 2, 3, 5), each evaluated per year and per model variant:
Price metrics use hours without slack (no load shedding and no dump): a slack hour prices
its zone at -/+100,000 EUR/MWh, a model artefact (5.100: one FR dump hour in 2023).
- prices, level (2023 only): median over the 5 zones of the hourly price MAE
  <= 21 EUR/MWh (OET pypsa-eur-backcast, median MAE 2023);
- prices, aggregate (each year): SMAPE of the daily load-weighted 5-zone price <= 21 %
  (Karkossa et al. 2026: 20.76 % on the daily load-weighted Europe-wide price; their
  formula is not printed, the standard one is used: mean |m - o| / ((|m| + |o|) / 2) x 100);
- flows (each year, each Belgian border BE-FR, BE-NL, BE-DE_LU, BE-GB): model net flow
  has the observed sign in > 50 % of hours AND the annual net has the observed sign;
- import response (each year): share of day-to-day changes in BE residual load met by
  BE net imports (OLS without intercept on changes of daily means, as temp_phase3_log.md
  5.31), model within +/- 10 percentage points of observed, both computed by this code on
  the same inputs.
A variant passes G2 if it passes every test in both years (no per-year choice of variant).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "Europe/Brussels"
ZONES = ("BE", "FR", "NL", "DE_LU", "GB")
BE_BORDERS = ("BE-FR", "BE-NL", "BE-DE_LU", "BE-GB")
MAE_MAX_2023 = 21.0
SMAPE_MAX = 21.0
FLOW_SIGN_MIN = 50.0
IMPORT_TOL_PP = 10.0


def no_slack(hourly: pd.DataFrame, tol: float = 1e-3) -> pd.Series:
    """Hours where neither load shedding nor the dump is used (slack prices are artefacts)."""
    return (hourly["shedding_mw"] < tol) & (hourly["dump_mw"] < tol)


def price_mae(model: pd.Series, obs: pd.Series) -> float:
    return float((model - obs).abs().mean())


def smape(model: pd.Series, obs: pd.Series) -> float:
    """Standard SMAPE in %, mean over periods of |m - o| / ((|m| + |o|) / 2); periods with
    |m| + |o| = 0 are skipped."""
    den = (model.abs() + obs.abs()) / 2
    ok = den > 0
    return float(((model - obs).abs()[ok] / den[ok]).mean() * 100)


def load_weighted_daily(prices: pd.DataFrame, load: pd.DataFrame) -> pd.Series:
    """Hourly price weighted across zones by the hourly load, then the daily (Brussels)
    load-weighted mean."""
    num = (prices[list(ZONES)] * load[list(ZONES)]).sum(axis=1)
    den = load[list(ZONES)].sum(axis=1)
    day = num.index.tz_convert(TZ).date
    return num.groupby(day).sum() / den.groupby(day).sum()


def flow_sign(model: pd.Series, obs: pd.Series) -> tuple[float, bool]:
    """(% hours with the observed sign, annual net with the observed sign); values rounded
    to the MW so that hours at ~0 on both sides agree."""
    pct = float((np.sign(model.round(0)) == np.sign(obs.round(0))).mean() * 100)
    return pct, bool(np.sign(model.sum()) == np.sign(obs.sum()))


def daily_share(response: pd.Series, residual_load: pd.Series) -> float:
    """OLS slope without intercept of the day-to-day change of the daily mean response on
    the day-to-day change of the daily mean residual load (temp_phase3_log.md 5.31)."""
    day = residual_load.index.tz_convert(TZ).date
    x = residual_load.groupby(day).mean().diff()
    y = response.groupby(day).mean().diff()
    ok = x.notna() & y.notna()
    return float((x[ok] * y[ok]).sum() / (x[ok] ** 2).sum())


def evaluate(year: int, hourly: pd.DataFrame, balance: pd.DataFrame, da: pd.DataFrame,
             flows: pd.DataFrame) -> list[dict]:
    """All G2 tests for one year and one variant: rows (test, item, value, threshold, pass)."""
    rows = []

    def row(test, item, value, threshold, ok):
        rows.append({"year": year, "test": test, "item": item, "value": value,
                     "threshold": threshold, "pass": ok})

    idx = hourly.index
    ok_h = no_slack(hourly)
    model_p = pd.DataFrame({z: hourly[f"price_{z}"] for z in ZONES})
    obs_p = da.loc[idx, list(ZONES)]
    maes = {z: price_mae(model_p.loc[ok_h, z], obs_p.loc[ok_h, z]) for z in ZONES}
    for z in ZONES:
        row("prices", f"mae_{z}", maes[z], "", None)
        row("prices", f"spearman_{z}", float(model_p.loc[ok_h, z].corr(obs_p.loc[ok_h, z], method="spearman")),
            "", None)
    med = float(np.median(list(maes.values())))
    row("prices", "mae_median_5_zones", med, f"<= {MAE_MAX_2023} (2023)",
        (med <= MAE_MAX_2023) if year == 2023 else None)
    load = pd.DataFrame({z: balance.loc[idx, f"{z}|load"] for z in ZONES})
    s = smape(load_weighted_daily(model_p[ok_h], load[ok_h]), load_weighted_daily(obs_p[ok_h], load[ok_h]))
    row("prices", "smape_daily_load_weighted", s, f"<= {SMAPE_MAX}", s <= SMAPE_MAX)

    for b in BE_BORDERS:
        a, c = b.split("-", 1)
        obs = flows.loc[idx, f"{a}->{c}"] - flows.loc[idx, f"{c}->{a}"]
        pct, net_ok = flow_sign(hourly[f"flow_{b}"], obs)
        row("flows", f"sign_pct_{b}", pct, f"> {FLOW_SIGN_MIN}", pct > FLOW_SIGN_MIN)
        row("flows", f"annual_net_twh_{b}", float(hourly[f"flow_{b}"].sum() / 1e6),
            f"observed {obs.sum() / 1e6:.2f}", net_ok)

    resid = balance.loc[idx, "BE|load"] - balance.loc[idx, "BE|fixed_renewable"]
    boundary = balance.loc[idx, "BE|boundary_net_import"]
    imp_obs = balance.loc[idx, "BE|modelled_net_import"] + boundary
    imp_mod = boundary - sum(hourly[f"flow_{b}"] for b in BE_BORDERS)
    sh_obs, sh_mod = daily_share(imp_obs, resid), daily_share(imp_mod, resid)
    row("import", "daily_import_share_observed", sh_obs * 100, "", None)
    row("import", "daily_import_share_model", sh_mod * 100, f"observed +/- {IMPORT_TOL_PP} pp",
        abs(sh_mod - sh_obs) * 100 <= IMPORT_TOL_PP)
    return rows


def g2_verdict(table: pd.DataFrame) -> pd.Series:
    """Per variant: True if every test with a pass/fail rule passes in every year."""
    judged = table[table["pass"].notna()]
    return judged.groupby("variant")["pass"].all()

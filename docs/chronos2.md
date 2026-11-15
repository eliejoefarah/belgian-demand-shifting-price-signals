# Chronos-2: how it works and how this thesis uses it

Written 10 Nov 2026 (Phase 4). Facts about the model are taken from the installed package
(`chronos-forecasting` 2.3.2: its README/METADATA and the source in `chronos/chronos2/`) and from
the downloaded model config (`~/.cache/huggingface/hub/models--amazon--chronos-2/.../config.json`).
Decisions and results are logged in `temp_phase4_log.md`.

## Links

- Code: <https://github.com/amazon-science/chronos-forecasting> (Apache-2.0)
- Model weights: <https://huggingface.co/amazon/chronos-2> (120M parameters; a 28M "small" variant also exists)
- Technical report: Ansari et al. 2025, *Chronos-2: From Univariate to Universal Forecasting*, arXiv:2510.15821, <https://arxiv.org/abs/2510.15821>
- First Chronos paper (background): Ansari et al. 2024, *Chronos: Learning the Language of Time Series*, TMLR, <https://arxiv.org/abs/2403.07815>

## 1. What Chronos-2 is

Chronos-2 is a **pretrained forecasting model**, the time-series equivalent of a large language
model. Amazon trained it once on a large collection of real and synthetic time series. We use it
**zero-shot**: we don't train or fine-tune it on Belgian data. We give it a stretch of history and
it returns a forecast. It handles three kinds of input in the same call:

- the **target** series (what we want to forecast, e.g. Belgian gas generation);
- **past covariates**: other series known only up to the forecast time;
- **known-future covariates**: series whose future values are already known when the forecast is
  made, e.g. Elia's day-ahead wind forecast for tomorrow.

The output is a **probabilistic forecast**: 21 quantiles (1 %, 5 %, 10 %, …, 50 %, …, 99 %) for
every future step, not just a single number.

## 2. How it works inside (simplified)

Architecture from the model config: an **encoder-only transformer** (T5 family), 12 layers,
hidden size 768, 12 attention heads.

1. **Scaling.** Each series is normalised separately (mean and spread of its own history, then an
   `arcsinh` squashing). The model therefore sees shapes, not megawatts, and the forecast is scaled
   back at the end. This is why one model works for MW, prices or temperatures.
2. **Patching.** Each scaled series is cut into **patches of 16 time steps** (16 hours for our
   hourly data). Each patch becomes one token, carrying its values, a mask for missing values, and
   its position in time. History can be up to **8192 steps** long (≈ 341 days of hourly data).
3. **Future slots.** Empty patches are appended after the history for the period to forecast (up to
   64 patches = 1024 steps). For the target they are empty. For known-future covariates they
   contain the known future values (e.g. tomorrow's 11AM wind forecast).
4. **Two kinds of attention in every layer** (`TimeSelfAttention` and `GroupSelfAttention` in
   `chronos2/layers.py`):
   - **time attention:** each patch looks at the other patches *of the same series* (how gas
     generation evolves over the past weeks, daily and weekly patterns);
   - **group attention:** each patch looks at the patches *of the other series in its group at the
     same time position* (target + its covariates). This is how information flows from "tomorrow's
     wind forecast is high" into "tomorrow's gas generation will be low".
5. **Direct multi-step output.** From the future slots of the target, the model outputs all 21
   quantiles for every future step **in one pass**. There is no step-by-step (autoregressive)
   generation and no sampling, so a forecast takes about 0.3 s on the laptop CPU.

So what the model learned in pretraining is general know-how: how to read seasonality, trends and
relations between a target and its covariates **from the context it is given**. The specific
relation "Belgian gas falls when wind rises" is inferred on the fly from the history we pass in,
which is why the length and content of the context matter.

## 3. How we call it

```python
from chronos import Chronos2Pipeline
pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
pred = pipe.predict_df(
    context_df,               # history: timestamp, item_id, target, covariate columns
    future_df=future_df,      # future period: timestamp, item_id, known-future covariate columns
    prediction_length=34,     # hours from the cutoff to the end of the delivery day
    quantile_levels=[0.1, 0.5, 0.9],
)
# pred columns: item_id, timestamp, target_name, predictions, 0.1, 0.5, 0.9
```

A covariate that appears in `context_df` **and** in `future_df` is treated as known-future. One
that appears only in `context_df` is a past-only covariate. Timestamps are passed without time
zone (we convert to UTC first).

Installed on the laptop (CPU only): `torch` 2.15.0+cpu, `chronos-forecasting` 2.3.2, frozen in
`environment.yml` (commit `68dcbd1`). No GPU or HPC needed.

## 4. How this thesis uses it

### 4.1 The forecasting problem

The house MPC re-plans at **14:00 Brussels on day D-1**, when day-ahead prices for D are known.
The signal it receives for D must be built from information available at that moment. So for each
delivery day D:

- **cutoff:** 14:00 Brussels on D-1;
- **context:** hourly history up to the cutoff (from 2021 on, so that early-2022 days also have
  long history);
- **forecast window:** cutoff → 24:00 on D (34 hours); only D's 24 hours are scored and used;
- **output:** the median (point forecast) and quantiles (uncertainty) for each hour of D.

### 4.2 Inputs (only what is published before 14:00 on D-1)

Checked one by one with sources in `temp_phase4_log.md` §12:

| Input | Role | Source | Why it is allowed |
|---|---|---|---|
| Wind, day-ahead 11AM forecast | known-future covariate | Elia ods031, `data/elia_wind_*.csv` | field "published at 11AM" |
| Solar, day-ahead 11AM forecast | known-future covariate | Elia ods032, `data/elia_solar_*.csv` | same |
| Load, week-ahead forecast | known-future covariate | Elia ods001, `data/elia_load_*.csv` (only this column) | Elia: "snapshot of the D+6 forecast … updated at 5 p.m." |
| Day-ahead net position (market result) | known-future covariate | ENTSO-E, `data/entsoe_be_*_net_position_dayahead.csv` | market results published ~12:57 (EPEX MRC doc p. 6) |
| History of the target itself | context | ENTSO-E actuals (`data/entsoe_be_*_generation.csv`, `_load.csv`) and the Phase 3 series | past values, known at the cutoff |

**Excluded** (published after 14:00): Elia's 6PM day-ahead load forecast, the ENTSO-E day-ahead
load forecast (identical to it), Elia's day-ahead generation schedules (ods034, nomination deadline
15:00) and Elia's net position (ods023).

### 4.3 What we forecast (targets)

The end products are a **forecast gas share** and a **forecast marginal emission factor (MEF)**
for each hour of D. These feed the Phase 5 signal builder. Planned route (`PLAN.md` Phase 4):

1. Chronos-2 forecasts the hourly **merit demand D_t**, the energy left for the Belgian CCGTs
   (the input of `price_signals/dispatch_model.py`), plus the gas share directly.
2. The Phase 3 dispatch model is run on the forecast D_t with the **outages already announced**
   on D-1, giving the forecast MEF.
3. If the PyPSA 5-zone model (Phase 3 option (c)) is adopted, step 2 changes: either forecast the
   PyPSA MEF directly with Chronos-2, or forecast each zone's inputs (to decide after that model is
   validated).

### 4.4 Backtest and evaluation

- Every delivery day of **2022 and 2023** (~730 forecasts per target, a few minutes on the laptop).
- **Baselines:** persistence (same hour 2 days earlier, the last full day known at 14:00 D-1; and
  same hour one week earlier) and Chronos-2 **without covariates** (shows what the TSO forecasts
  add).
- **Errors:** MAE and RMSE, by hour of day and by season; for the quantiles, coverage of the
  P10–P90 band (should be ≈ 80 %).
- **Hour picking** (added 13 Nov): what the signal needs is the *order* of the hours, not their exact
  values. Per day, take the k hours with the lowest forecast and compute how much of the best possible
  reduction (the k truly lowest hours) they get. Result (k = 4, 2022–23): 88 % gas, 92 % gas share, 86 % MEF
  with covariates vs 59–65 % for persistence. Figure: `results/phase4/hour_picking.png`
  (`python -m visualization_scripts.phase4_hour_picking`); detail in `temp_phase4_log.md` §15–16.
- **Later (Phase 7):** compare the signal built from Chronos-2 forecasts with the one built from
  actual grid data (perfect foresight) and from persistence, and measure the CO₂ lost to forecast
  error.

### 4.5 Smoke test already done (9 Nov)

`experiments/phase4_chronos_test.py`: target = hourly Belgian gas generation, 5 Tuesdays in
Jan–Feb 2022, covariates = 11AM wind, 11AM solar and week-ahead load.

| | MAE (MW) |
|---|---|
| Chronos-2 with covariates | **428** |
| Chronos-2 without covariates | 773 |
| Naive (same hour 2 days earlier) | 1186 |

The covariates nearly halve the error. P10–P90 coverage was 73 % (nominal 80 %), so the bands were
slightly too narrow. This was a 5-day test only; the full backtest is the next step.

## 5. Caveats to state in the thesis

- **Zero-shot model, black box:** we don't control what it learned; we only validate it against
  baselines on our data.
- **Possible overlap with its training data:** pretrained models may have seen public energy
  series, possibly including ENTSO-E or Elia data from our test years. This could make the backtest
  look better than a truly new year would. **[TO BE VERIFIED]** the training-corpus list in the
  technical report (arXiv:2510.15821).
- **Real-time availability of the history:** we assume ENTSO-E actuals up to 14:00 D-1 are
  available at the cutoff (ENTSO-E publishes actual generation within about an hour). The
  persistence baselines use only full days to stay on the safe side.
- **Delayed market days:** on rare days the market results come out late (up to 14:20, EPEX MRC
  doc p. 8), when the net position wouldn't be known at 14:00. Accepted and stated, as for the
  day-ahead prices the MPC itself uses.

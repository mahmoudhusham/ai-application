# Welders - FX Market Direction & Regime Predictor

A university project that predicts the next-day direction of three currency
pairs (EURUSD, GBPUSD, USDJPY) from daily prices, detects whether the market
is trending or ranging, and combines both into BUY / SELL / HOLD signals.

Educational only. Nothing here places trades.

## Pipeline

```
prices -> clean + features -> direction model --\
                           -> regime detector ---+-> signal generator -> signals file
```

| Part                                  | Owner   |
|---------------------------------------|---------|
| Data pipeline, features, signal export | Mahmoud |
| Direction models                       | Khatab  |
| Regime detection, backtesting          | Kur     |

## Setup

Requires Python 3.12.

```powershell
git clone https://github.com/mahmoudhusham/ai-application
cd ai-application
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-deep.txt   # optional: GRU and Chronos models
```

Your prompt should start with `(.venv)` after activating. On macOS or Linux,
activate with `source .venv/bin/activate` instead.

## Where files live

| Folder        | Contents                                                    |
|---------------|-------------------------------------------------------------|
| `data/raw/`   | Prices as downloaded. Never edited by hand.                 |
| `data/clean/` | `prices.parquet` and `features_vN.parquet`, built by `src/`. |
| `src/`        | Pipeline code.                                              |
| `tests/`      | pytest tests.                                               |
| `reports/`    | Data dictionary and data quality report.                    |

## How to run

Run every command from the repository root with the environment activated.
Run the steps in this order: each one reads files made by earlier steps.

| Step | Command | Owner | Writes |
|---|---|---|---|
| 1 | `python src/build_all.py` | Mahmoud | all data: prices, hourly prices, events, features v1 and v2, validation tables |
| 2 | `python src/models/direction.py` | Khatab | `predictions/predictions_v1.csv`, `reports/validation_table.csv` |
| 2b | `python src/models/walk_forward.py --regimes data/clean/regimes_v0.csv` | Khatab | `predictions/predictions_v2.csv`, `reports/walk_forward_results.csv` |
| 2c | `python src/models/ablation.py --model logistic_regression --regimes data/clean/regimes_v0.csv` | Khatab | `reports/ablation_logistic_regression.csv` |
| 2d | `python src/models/zero_shot.py` | Khatab | `reports/zero_shot_results.csv` (needs `requirements-deep.txt`, downloads the model once) |
| 3 | `python -m src.regime.rule_based` | Kur | `data/clean/regimes_v0.csv` |
| 4 | `python -m src.backtest.run --regimes data/clean/regimes_v0.csv --start 2020-01-01 --end 2022-12-31` | Kur | `reports/backtest_results.csv`, `reports/figures/equity_curves.png` |
| 5 | `python -m src.regime.plot_regime --pair EURUSD` | Kur | `reports/figures/regime_EURUSD.png` |
| - | `python -m pytest` | all | runs all tests |

Always backtest with `--start 2020-01-01`: earlier predictions are on the
model's own training data and look better than they are.

`python src/build_all.py --download` downloads fresh raw prices and the
economic calendar first. It is not needed: the raw files are in the repo so
everyone uses identical data. Data sources are described in
`docs/data_sources.md`, and the draft signal file format in
`docs/signal_schema.md`.

To load the features in Python:

```python
import pandas as pd
features = pd.read_parquet("data/clean/features_v2.parquet")
```

Column meanings are in `reports/data_dictionary.md`. Known data problems are
in `reports/data_quality_report.md` and `reports/data_validation_v2.md`. The model results are in
`reports/direction_report.md` (Sprint 1) and `reports/direction_report_sprint2.md`
(Sprint 2), the model shortlist in `reports/model_shortlist.md`, and the regime
rule in `docs/regime_definition.md`.

The walk-forward scripts only read data up to 2022-12-31. The test period
(2023-01-01 onward) stays untouched until the final run in Sprint 3.

## Status

Sprint 1: done. Sprint 2 (data side, on yfinance until the paid API is
available): hourly prices, validation report, economic calendar, features v2,
leakage tests and a one-command rebuild. The signal schema is a draft waiting
for sign-off. Sprint 2 (models, on yfinance): walk-forward benchmark of logistic
regression, random forest, LightGBM, a GRU and Chronos; ablation of regime and
event flags; `predictions_v2.csv`.

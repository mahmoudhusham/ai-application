# Direction model report - Sprint 2

Owner: Khatab. Input: `data/clean/features_v2.parquet` (yfinance, 17,199 rows,
2004-09-03 to 2026-10-29) and `data/clean/regimes_v0.csv`. Every number below is
printed by the scripts in `src/models/` and saved in `reports/`. The paid API is
not available yet, so all results are on yfinance data.

## Split

| Period | Dates | Rows | Use |
|---|---|---|---|
| Training | 2004-09-03 to 2019-12-31 | 11,868 | grows block by block |
| Evaluation | 2020-01-01 to 2022-12-31 | 2,349 | 6 walk-forward blocks of 6 months |
| Test | 2023-01-01 to 2026-10-29 | 2,982 | **not read by any script** |

Proposed test period (decision 4): 2023-01-01 onward. It matches Sprint 1 and
Kur's backtest commands (`--start 2020-01-01 --end 2022-12-31`), and leaves
almost four years for the final run.

**Walk-forward.** For each 6-month block the model is retrained on all data
before the block, then predicts the block. Settings are tuned only on data
before 2020 (time-ordered cross-validation). Probabilities are calibrated with a
sigmoid fitted on the latest 20% of each training window.

## 1. yfinance vs paid data

Not run yet: features v1 on the paid data does not exist. The code is ready:
`python src/models/direction.py --features <paid file> --label paid` writes
`reports/validation_table_paid.csv` next to the yfinance table.

## 2. Benchmark (same 2,349 evaluation rows for every model)

| Model | Probabilities | Accuracy | Balanced acc | AUC | Brier | Log loss |
|---|---|---|---|---|---|---|
| always_up | baseline | 0.507 | 0.500 | | | |
| repeat_yesterday | baseline | 0.503 | 0.503 | | | |
| coin_flip | baseline | 0.488 | 0.488 | | | |
| base_rate (share of UP days) | baseline | | | | 0.2500 | **0.6932** |
| logistic_regression | calibrated | 0.502 | 0.499 | 0.496 | 0.2506 | 0.6943 |
| random_forest | calibrated | 0.495 | 0.491 | 0.487 | 0.2504 | 0.6940 |
| lightgbm | calibrated | 0.499 | 0.494 | 0.483 | 0.2501 | 0.6933 |
| gru | calibrated | 0.498 | 0.495 | 0.488 | 0.2503 | 0.6938 |
| chronos_zero_shot | zero-shot | 0.511 | 0.511 | 0.501 | 0.2533 | 0.7000 |

Raw (uncalibrated) scores are in `reports/walk_forward_results.csv`. The best raw
AUC was logistic regression at 0.503. The Chronos row is in
`reports/zero_shot_results.csv`.

**Reading.** No model beats the base rate. Every log loss is at or above 0.6932,
the score of always answering "the usual share of UP days". Every AUC is within
0.024 of 0.5, which is about two standard errors for 2,349 predictions. The
models, from the simplest to the GRU and the pretrained foundation model, find
no usable signal.

**Foundation model.** Chronos-Bolt small, given the last 256 daily returns of
each pair, no training. Its accuracy of 0.511 is within noise (about 2 points
for 2,349 predictions) and its AUC of 0.501 shows no ranking ability. Its
probabilities are spread widely (0.18 to 0.85, standard deviation 0.056) but
carry no information, so its log loss (0.700) is the worst in the table: it is
confidently wrong. This matches the studies in the shortlist, where pretrained
models gave only small, rare gains over a random walk on financial returns.

## 3. Engineered features: v1 vs v2

Same walk-forward blocks, same evaluation rows, same models.

| Features | Model | AUC | Log loss |
|---|---|---|---|
| v1 (10 features) | logistic_regression | 0.487 | 0.6946 |
| v2 (33 inputs with regime) | logistic_regression | 0.496 | 0.6943 |
| v1 | lightgbm | 0.483 | 0.6933 |
| v2 | lightgbm | 0.483 | 0.6933 |

The v2 features did not measurably change the result. Source:
`reports/walk_forward_results_features_v1.csv`.

## 4. Ablation (calibrated probabilities, same dates)

| Model | Variant | Inputs | AUC | Log loss | Change in AUC | Effect |
|---|---|---|---|---|---|---|
| logistic_regression | all inputs | 33 | 0.496 | 0.6943 | | |
| | without regime | 31 | 0.498 | 0.6943 | +0.003 | no clear difference |
| | without event flags | 28 | 0.493 | 0.6939 | -0.003 | no clear difference |
| lightgbm | all inputs | 33 | 0.483 | 0.6933 | | |
| | without regime | 31 | 0.478 | 0.6937 | -0.005 | no clear difference |
| | without event flags | 28 | 0.490 | 0.6933 | +0.007 | no clear difference |
| | without sentiment | | | | | not available (news trial) |
| | without hourly features | | | | | cannot be tested yet (see below) |

A change counts only if it is larger than 0.024 AUC. Sources:
`reports/ablation_logistic_regression.csv`, `reports/ablation_lightgbm.csv`.

**Hourly features.** `features_hourly_v2.parquet` starts on 2024-12-23 because
Yahoo keeps only two years of hourly bars. All of it is inside the test period,
so testing it would mean tuning on test data. The script refuses to do this.
The ablation can run once the paid API provides older hourly bars.

## 5. Calibration and chosen model

**Chosen model: logistic regression** (C = 0.001, chosen by cross-validation on
data before 2020). Rule: pick the model with the lowest calibrated log loss only
if it beats the base rate and its AUC is above 0.5 by more than noise. No model
did, so the simplest one is kept. Its very small C means the tuning itself
preferred almost no use of the features.

`predictions/predictions_v2.csv`: 2,349 rows, 2020-01-01 to 2022-12-30,
evaluation dates only, `model_version` v2.0.

| prob_up | Value |
|---|---|
| Mean | 0.502 |
| Standard deviation | 0.018 |
| Middle half | 0.497 to 0.509 |
| Days at 0.55 or above | 19 (0.8%) |
| Days at 0.45 or below | 31 (1.3%) |

**Pipeline check with Kur's backtester** (2020 to 2022, starting thresholds
0.55 / 0.45, default costs): direction-only signals made 31 trades and lost
6.5%; with the regime filter, 14 trades and -3.8%. This only confirms the file
works end to end; the backtest results are Kur's to report.

## Problems found and decisions

**Calibration could flip a model.** With no real signal, the sigmoid sometimes
learned a negative slope on the calibration slice and reversed the model's
ranking (LightGBM's AUC fell from 0.500 to 0.477). Rule: a zero or negative
slope now returns the share of UP days instead. Tested in
`tests/test_walk_forward.py`.

**"Lowest log loss" alone picked a model with the worst AUC.** Differences in
the fourth decimal are noise. The choice now also requires beating the base rate
and an AUC above 0.5 by more than two standard errors.

**Chronos 3.0 renamed an argument** (`context` to `inputs`). Fixed and checked
against the installed library.

**Regime inputs use same-day high and low.** Mahmoud's validation report shows
the ADX level itself does not leak (AUC 0.49). Only ADX and the TRENDING flag
enter the model, not the directional part. To recheck if Kur's regime v1 changes
its inputs.

## Known limitations

- All results are on yfinance data; the paid data may change them.
- One model is shared by all pairs.
- The GRU uses fixed settings (20-day window, 16 units) and was not tuned.
- The foundation model sees only past daily returns, not the other features.
- Sentiment (Kur's trial) and hourly features (two years of history) could not
  be tested.
- The evaluation period is three years; a gain smaller than about 2.4 AUC points
  cannot be told apart from luck.

## Output files

| File | Content |
|---|---|
| `src/models/direction.py` | first models; `--label` keeps runs on other data separate |
| `src/models/walk_forward.py` | walk-forward benchmark, calibration, model choice, `predictions_v2.csv` |
| `src/models/ablation.py` | ablation study |
| `src/models/sequence_model.py` | GRU challenger |
| `src/models/zero_shot.py` | Chronos foundation model reference |
| `reports/model_shortlist.md` | model shortlist |
| `reports/walk_forward_results*.csv`, `reports/ablation_*.csv`, `reports/zero_shot_results.csv` | result tables |
| `predictions/zero_shot_predictions.csv` | Chronos probabilities, evaluation dates only |
| `predictions/predictions_v2.csv` | `date, pair, prob_up, model_version` |
| `tests/test_walk_forward.py`, `tests/test_models_extra.py` | 13 tests (44 in the repo, all passing) |

## How to rerun

```
pip install -r requirements.txt
pip install -r requirements-deep.txt          # GRU and foundation model
python src/models/walk_forward.py --regimes data/clean/regimes_v0.csv
python src/models/walk_forward.py --features data/clean/features_v1.parquet --label features_v1 --models logistic_regression,lightgbm
python src/models/ablation.py --model logistic_regression --regimes data/clean/regimes_v0.csv
python src/models/ablation.py --model lightgbm --regimes data/clean/regimes_v0.csv
python src/models/zero_shot.py
python -m pytest
```

## Next steps

- Rerun everything on the paid data when it arrives (sections 1 and 2).
- Add sentiment to the ablation if the news trial is a go.
- Sprint 3: freeze the model and run it once on 2023-01-01 onward.

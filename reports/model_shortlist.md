# Model shortlist - daily FX direction

Scope: which models have held up for daily FX and crypto direction, and which
of them we benchmark. Evidence is taken from the studies listed in the team
plan (numbers in brackets refer to its source list). This note only argues
what is worth testing; the tests decide what we keep.

## What the evidence says

| Model family | Evidence | Our reading |
|---|---|---|
| Logistic regression | On daily direction for 8 FX pairs, it beat neural nets on risk-adjusted results [4] | Strong, cheap baseline. Always tuned and always in the benchmark. |
| Gradient boosting (LightGBM, XGBoost) | LightGBM was among the best in a crypto comparison [5], and a pretrained model lost to CatBoost in another test [8] | Main candidate for tabular features. |
| GRU / LSTM | Crypto studies disagree: GRU and LightGBM best in one [5], LSTM favoured in another [6] | One challenger only, trained under the same walk-forward test. |
| Pretrained forecasting models (Chronos, TimesFM) | Small, rare gains over a random walk on financial returns [7]; lost to CatBoost in another test [8] | One zero-shot model as a no-training reference, not a main candidate. |
| Random forest | Not singled out by these studies | Kept from the first model, as a continuity check. |

## What the evidence does not say

- **There is no single proven model.** The studies disagree, mostly because
  they use different assets, periods, costs and test designs.
- **Published accuracies near 80% are a warning sign.** Honest daily FX
  results sit near 50%, so very high numbers usually mean look-ahead leakage,
  a test set used for tuning, or costs ignored.
- **Crypto results do not transfer automatically.** Crypto trends and volatility
  differ from FX, so a model that wins there is a candidate, not an answer.

## What we benchmark

| Model | Why | Status |
|---|---|---|
| Tuned logistic regression | Best evidence for daily FX direction [4] | in `walk_forward.py` |
| LightGBM (XGBoost as alternative) | Strong on tabular features [5][8] | in `walk_forward.py` |
| Random forest | Continuity with the first model | in `walk_forward.py` |
| One GRU or LSTM | Crypto evidence is mixed [5][6] | to add |
| One zero-shot foundation model | No-training reference [7][8] | to add |

## Rules for a fair comparison

1. **Same walk-forward blocks and the same dates for every model.** The test
   period stays untouched until the final run.
2. **Same features for every model**, so differences come from the model.
3. **Settings are tuned only on data before the evaluation period.**
4. **Probabilities are calibrated the same way for every model**, and we compare
   AUC, Brier score and log loss besides accuracy.
5. **Baselines are scored on the same dates**: always-up, repeat-yesterday and
   coin-flip.
6. **A tiny gain is not a win.** With a few thousand evaluation rows, differences
   of one or two points are noise. If nothing clearly beats the simple models,
   the simplest one is kept.
7. **Any result far above 55% accuracy triggers a leakage check before it is
   reported.**

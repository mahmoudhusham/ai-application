# Data validation report - Sprint 2

Owner: Mahmoud. Run `python src/validate.py` to reproduce every number; the
tables are saved in `reports/validation_v2/`.

**Scope.** The paid API is not available yet, so this report validates the
yfinance data with the tool that will later validate the paid data. The
`compare_sources` function is ready for the "paid vs yfinance" comparison.

## 1. Quality checks (raw and clean daily data)

| Check | EURUSD | GBPUSD | USDJPY | After cleaning |
|---|---|---|---|---|
| Duplicate dates | 0 | 0 | 0 | 0 |
| Missing prices | 0 | 0 | 0 | 0 |
| Weekend rows | 0 | 0 | 0 | 0 |
| Prices at or below 0 | 0 | 0 | 0 | 0 |
| OHLC rules broken | 128 | 104 | 263 | 0 (repaired) |
| Reversing 3% spikes | 5 | 0 | 4 | 0 (dropped) |
| Gaps over 4 days | 3 | 2 | 3 | unchanged (not filled) |
| Longest gap | 18 days | 6 days | 18 days | unchanged |

Same picture as Sprint 1. The hourly data (35,960 bars, December 2024 to
November 2026) has no duplicates, missing or non-positive prices, and no OHLC
breaks.

## 2. Main finding: the daily close is not an end-of-day price after 2010

Yahoo changed how it builds FX daily bars around 2010.

| Period | Close vs open (median gap) | Next open vs close | What the close is |
|---|---|---|---|
| 2003-2009 | 0.26% to 0.48% | about 0.01% | the price at the **end** of day D |
| 2011-2026 | 0.00% to 0.01% | 0.21% to 0.39% | a snapshot at the **start** of day D, the same moment as the open |

The high and low did not change: they still cover the whole of day D.

**How we know the time.** Rebuilding daily bars from the hourly bars, the
daily high and low match a midnight-to-midnight **London** day almost exactly
(median difference 0.007% to 0.026%). The daily close matches the close of
the **00:00-01:00 London** hourly bar best (0.008% to 0.026%), and the close
of the last hour of the day badly (0.23% to 0.29%, with only 47% to 51% of
days even moving in the same direction).

**Why it matters (golden rule).** After 2010, the high and low of day D are
recorded *after* the close of day D. They describe the same period as the
label. Measured directly: "where the close sits in today's high-low range"
predicts `next_day_up` with an AUC of 0.09 to 0.14 every year since 2011
(0.5 = no information; this far from 0.5 is a near-perfect leak). Before 2010
it is 0.42 to 0.51.

**What is safe and what is not:**

| Use on row D | Safe? |
|---|---|
| Closes up to and including D | yes |
| `next_day_up` (close D+1 vs close D) | yes. After 2010 it describes the move during day D |
| High, low of day D | **no** |
| High, low of day D-1 or earlier | yes |
| Hourly bars that end by 00:00 London on day D | yes |
| Scheduled event dates (FOMC, ECB, NFP) | yes, known in advance |

**Impact on existing work:**

- **features_v1 (Sprint 1):** checked, no leak. No v1 feature predicts the
  label alone (AUC 0.48 to 0.51). `atr_14_pct` uses same-day high/low, but only
  as a range size, which does not reveal direction. features_v2 still lags it.
- **Kur's regimes:** the ADX value itself shows no leak (AUC 0.49), but its
  inputs use same-day high/low. The directional part (+DI minus -DI) does leak
  (AUC 0.56). Worth Kur lagging the high/low inputs by one day.
- **Kur's backtester:** a position from close D to close D+1 is held from the
  start of day D to the start of day D+1. The logic is unchanged, but "close"
  means about 00:00 London.

## 3. Time zone

- Hourly bars come with a London offset (`+00:00` in winter, `+01:00` in
  summer) and are stored in UTC.
- Daily bars follow London midnight. The daily-close moment differs by source
  and must be measured again for the paid API.

## 4. Still to do when the paid data arrives

- [ ] Run `quality_table` on it.
- [ ] Run `hourly_alignment` on paid daily vs paid hourly to find its close time.
- [ ] Run `compare_sources(paid, yfinance)` on the overlapping years and
      record every difference here.
- [ ] Check whether it has bid/ask or spread (Kur needs it for costs).

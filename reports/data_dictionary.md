# Data dictionary

Covers the two shared files built by the data pipeline. Pairs: EURUSD, GBPUSD,
USDJPY. One row per trading day per pair ("long" format).

**What a day means (corrected in Sprint 2).** Prices come from Yahoo Finance
daily bars. The high and low cover midnight to midnight London time. The close
does not always mean the end of that day: until 2009 it is the end-of-day
price, but from about 2010 it is a snapshot taken at about 00:00 London at the
START of day D. So since 2010, day D's high and low are recorded after day
D's close and must not be used on row D. Details in
`reports/data_validation_v2.md`.

**Golden rule.** Every feature on a row dated D uses only prices up to and
including the close of D. Only the label looks forward, to the next row.

## prices.parquet

Location: `data/clean/prices.parquet`. Built by `python src/clean.py`.
17,839 rows, 2003-12-01 to 2026-10-30.

| Column | Type | Meaning |
|---|---|---|
| `date` | date | Trading day (London time). Monday to Friday only. |
| `pair` | text | `EURUSD`, `GBPUSD` or `USDJPY`. |
| `open` | number | First price of the day. |
| `high` | number | Highest price of the day. Always >= open, close and low. |
| `low` | number | Lowest price of the day. Always <= open, close and high. |
| `close` | number | Last price of the day. |

A pair name reads "base then quote": EURUSD = 1.10 means one euro costs 1.10
dollars. USDJPY = 157 means one dollar costs 157 yen.

## features_v1.parquet

Location: `data/clean/features_v1.parquet`. Built by `python src/features.py`.
17,776 rows, 2003-12-29 to 2026-10-29. No missing values.

All features are computed separately for each pair. All are ratios or
percentages, so they are comparable between EURUSD (about 1.1) and USDJPY
(about 157).

| Column | Meaning | Formula | Looks back |
|---|---|---|---|
| `date` | Trading day | | |
| `pair` | Currency pair | | |
| `ret_1d` | Today's return | close / previous close - 1 | 1 day |
| `ret_lag1` | Yesterday's return | `ret_1d` from 1 row earlier | 2 days |
| `ret_lag2` | Return 2 days ago | `ret_1d` from 2 rows earlier | 3 days |
| `ret_lag3` | Return 3 days ago | `ret_1d` from 3 rows earlier | 4 days |
| `ret_lag5` | Return 5 days ago | `ret_1d` from 5 rows earlier | 6 days |
| `ma_5_ratio` | Close against its 5-day average | close / mean of last 5 closes - 1 | 5 days |
| `ma_20_ratio` | Close against its 20-day average | close / mean of last 20 closes - 1 | 20 days |
| `rsi_14` | Relative Strength Index, 0 to 100 | 100 - 100 / (1 + average gain / average loss), Wilder smoothing over 14 days | all history, mostly the last ~14 days |
| `atr_14_pct` | Average True Range as a fraction of close | Wilder average over 14 days of the true range, divided by close | all history, mostly the last ~14 days |
| `vol_20` | Rolling volatility | standard deviation of the last 20 `ret_1d` values | 21 days |
| `next_day_up` | **Label.** 1 if the next row's close is higher than this row's close, else 0 | next close > close | looks FORWARD 1 row |

Notes:

- **True range** for a day is the largest of: high - low, |high - previous
  close|, |low - previous close|.
- **Wilder smoothing** is an exponential average where the newest value gets
  weight 1/14 and the previous average gets weight 13/14.
- **RSI reading:** above 70 is usually called overbought, below 30 oversold.
- **Label ties:** if the next close equals today's close the label is 0
  (77 rows across all pairs).
- **Dropped rows:** the first 20 rows of each pair (not enough history for the
  20-day windows) and the last row of each pair (no next day, so no label).
- **"Next row" is the next available trading day.** After a data gap this can
  be more than one calendar day later. See the data quality report.

## Sprint 2 files

### prices_hourly.parquet

Location: `data/clean/prices_hourly.parquet`. Built by `python src/clean_hourly.py`.
35,960 rows, 2024-12-19 to 2026-11-30 (Yahoo only keeps two years of hourly bars).

| Column | Type | Meaning |
|---|---|---|
| `bar_start` | timestamp, UTC | When the hour began. The bar ends one hour later. |
| `pair` | text | `EURUSD`, `GBPUSD` or `USDJPY`. |
| `open`, `high`, `low`, `close` | number | Prices within that hour. |

### events.csv

Location: `data/clean/events.csv`. Built by `python src/events.py` from
`data/raw/calendar/events_raw.csv`. One row per trading date and per
(currency, event type).

| Column | Type | Meaning |
|---|---|---|
| `date` | date | Trading day. |
| `currency` | text | `USD`, `EUR`, `GBP` or `JPY`. |
| `event_type` | text | `rate_decision` (Fed, ECB, Bank of England, Bank of Japan) or `nfp` (US non-farm payrolls). |
| `days_until_event` | integer | Weekdays until the next scheduled event of this type. 0 = today. |

Sources and coverage (2003 to 2027):

| Currency | Event | Source |
|---|---|---|
| USD | rate decision | FOMC meeting pages, federalreserve.gov (last day of each meeting) |
| EUR | rate decision | ECB monetary policy decision pages, ecb.europa.eu (2027 dates not published yet) |
| GBP | rate decision | Bank of England MPC voting history spreadsheet + upcoming MPC dates page |
| JPY | rate decision | Bank of Japan meeting minutes pages + meeting schedule page (last day of each meeting) |
| USD | nfp | BLS release rule (third Friday after the week containing the 12th) |

Unscheduled meetings are excluded because nobody knew them in advance
(listed in `NOT_SCHEDULED` in `src/fetch_calendar.py`). A few Bank of England
dates are corrected from vote day to announcement day.

Known limits:
- **CPI is not included.** The US CPI schedule is only on bls.gov, which blocks
  scripts; euro area, UK and Japan CPI schedules have no machine-readable
  history back to 2003.
- NFP dates moved by US government shutdowns (October 2013, autumn 2025) are
  not corrected.
- Bank of Japan 2003-2005 shows 15-16 meetings a year; a few of these may be
  extra meetings that were not scheduled in advance.

### features_v2.parquet

Location: `data/clean/features_v2.parquet`. Built by `python src/features_v2.py`.
17,199 rows, 2004-09-03 to 2026-10-29 (5,733 per pair). No missing values.

Timing: closes up to D; high and low up to D-1; scheduled event dates.

| Column | Meaning |
|---|---|
| `ret_1d`, `ret_lag1/2/3/5` | As in v1. |
| `ret_5d`, `ret_10d`, `ret_20d` | Return over the last 5, 10, 20 days. |
| `ma_5_ratio`, `ma_20_ratio`, `ma_50_ratio`, `ma_200_ratio` | close / N-day average - 1. |
| `ma_20_slope` | 20-day average / its value 5 days earlier - 1. |
| `ma_50_slope` | 50-day average / its value 10 days earlier - 1. |
| `rsi_14` | As in v1. |
| `vol_5`, `vol_20`, `vol_60` | Standard deviation of daily returns over 5, 20, 60 days. |
| `vol_ratio_5_60` | vol_5 / vol_60: is volatility rising? |
| `atr_14_pct_prev` | v1's ATR, but using high/low up to D-1 only. |
| `range_pct_prev` | (high - low) / close of day D-1. |
| `day_of_week` | 0 = Monday ... 4 = Friday. |
| `ret_1d_EURUSD`, `ret_1d_GBPUSD`, `ret_1d_USDJPY` | Same-day return of each pair (cross-pair moves). |
| `usd_strength_1d` | Average dollar move: (-EURUSD - GBPUSD + USDJPY returns) / 3. |
| `ev_rate_today`, `ev_rate_tomorrow` | 1 if a rate decision for either currency of the pair is on D / the next weekday. |
| `ev_nfp_today`, `ev_nfp_tomorrow` | Same for US non-farm payrolls. |
| `ev_days_to_next` | Weekdays until the next event of any type, capped at 10. |
| `next_day_up` | Label, as in v1. |

Dropped rows: the first 200 of each pair (the 200-day average needs history),
the last row of each pair (no label), and dates where another pair has no price.

### features_hourly_v2.parquet

Location: `data/clean/features_hourly_v2.parquet`. 1,437 rows,
2024-12-23 to 2026-10-29. Join to features_v2 on `date` and `pair`.
Kept separate because two years of hourly history would cut features_v2 down
to two years.

| Column | Meaning |
|---|---|
| `hr_realized_vol_24h` | Square root of the sum of squared hourly log returns over the last 24 hourly bars. |
| `hr_ret_6h` | Log return over the last 6 hourly bars. |

Only hourly bars that ended by 00:00 London on day D are used.


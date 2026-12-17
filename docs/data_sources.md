# Data sources and how to get them

Owner: Mahmoud. Status: Sprint 2, built on **yfinance as a stand-in** because
the paid API is not available yet. When it arrives, only the download step
changes; every file after it keeps the same columns.

## What is in the repo

| File | Source | Coverage | In git? |
|---|---|---|---|
| `data/raw/{PAIR}.csv` | Yahoo daily bars (`src/download.py`) | 2000/2003 to 2026-10-30 | yes |
| `data/raw/hourly/{PAIR}.csv` | Yahoo hourly bars (`src/download_hourly.py`) | 2024-12-19 to 2026-11-30 | yes |
| `data/raw/calendar/events_raw.csv` | Fed, ECB, Bank of England and Bank of Japan websites, and the BLS release rule (`src/fetch_calendar.py`) | 2003 to 2027 | yes |

Pairs: EURUSD, GBPUSD, USDJPY (the Sprint 1 pairs; the paid-API pair list is
still an open team decision).

**Teammates do not need to download anything.** The raw snapshots are
committed, and `python src/build_all.py` rebuilds every clean file from them.
Re-running the download scripts is only needed to refresh the data, and will
give slightly different numbers because Yahoo revises its history.

## Limits of the stand-in data

- **Hourly history is short.** Yahoo only serves the last 730 days of hourly
  bars, so hourly features exist from December 2024 only. That is why they
  live in a separate file (`features_hourly_v2.parquet`) instead of inside
  `features_v2.parquet`.
- **No bid/ask or spread.** Kur's cost assumptions stay as fixed spreads.
- **Economic calendar has no CPI.** bls.gov blocks scripts, so US CPI release
  dates could not be downloaded. They can be added later by saving the BLS
  release schedule pages by hand.
- **The calendar does not update itself.** Run
  `python src/build_all.py --download` (or `python src/fetch_calendar.py`) to
  pick up newly announced meeting dates. NFP dates are generated up to
  `LAST_YEAR` in `src/fetch_calendar.py`.
- **Daily close timing changes around 2010.** See
  `reports/data_validation_v2.md`. This affects which columns may be used.

## When the paid API arrives

1. Check the licence: what may be committed and shared. Until then, add the
   paid raw folder to `.gitignore` and keep it out of git.
2. Write `src/download_paid.py` that saves raw files in a new folder, for
   example `data/raw/paid/`. Do not overwrite the yfinance snapshots: they
   are the comparison baseline.
3. Run `python src/validate.py` with the paid data to compare it with yfinance
   on the overlapping years, and to find its daily close time.
4. Point the cleaning scripts at the paid folder and rebuild.
5. Document here how teammates get access (shared drive, API key per person).

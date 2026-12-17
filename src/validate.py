"""Data validation for Sprint 2: run the quality checks on any price source.

Written so it works the same on yfinance today and on the paid API later:
  - quality_table:     gaps, duplicates, weekend rows, bad prices, spikes
  - close_timing:      is the daily close an end-of-day price? (per year)
  - hourly_alignment:  which London hour does the daily close match?
  - compare_sources:   two daily sources side by side on their shared days

Run:  python src/validate.py      (writes reports/validation_v2/*.csv)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PAIRS = ["EURUSD", "GBPUSD", "USDJPY"]
PRICE_COLS = ["open", "high", "low", "close"]
OUT = Path("reports/validation_v2")


def load_raw_daily(folder="data/raw"):
    """Read the raw Yahoo daily CSVs into one long table, without cleaning."""
    parts = []
    for pair in PAIRS:
        df = pd.read_csv(f"{folder}/{pair}.csv", header=[0, 1], index_col=0, parse_dates=True)
        df.columns = df.columns.droplevel(0).str.lower()
        df = df[PRICE_COLS].rename_axis("date").reset_index()
        df.insert(1, "pair", pair)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def quality_table(prices):
    """One row per pair with the Sprint 1 checks, so any source can be compared."""
    rows = []
    for pair, g in prices.sort_values(["pair", "date"]).groupby("pair"):
        ret = g["close"].pct_change()
        gap = g["date"].diff().dt.days
        rows.append({
            "pair": pair,
            "rows": len(g),
            "first": g["date"].min().date(),
            "last": g["date"].max().date(),
            "duplicate_dates": int(g["date"].duplicated().sum()),
            "missing_prices": int(g[PRICE_COLS].isna().any(axis=1).sum()),
            "weekend_rows": int((g["date"].dt.day_of_week >= 5).sum()),
            "not_positive": int((g[PRICE_COLS] <= 0).any(axis=1).sum()),
            "ohlc_breaks": int(((g["high"] < g[PRICE_COLS].max(axis=1)) |
                                (g["low"] > g[PRICE_COLS].min(axis=1))).sum()),
            "gaps_over_4_days": int((gap > 4).sum()),
            "longest_gap_days": int(gap.max()),
            "spikes_3pct_reversed": int(((ret.abs() > 0.03) & (ret.shift(-1).abs() > 0.03) &
                                         (ret * ret.shift(-1) < 0)).sum()),
            "flat_bars": int((g["high"] == g["low"]).sum()),
        })
    return pd.DataFrame(rows)


def close_timing(prices):
    """Per year: does the close behave like an end-of-day price?

    - close_vs_open: median |close/open - 1|. Near 0 means open and close are
      snapshots taken at the same moment, not the start and end of the day.
    - next_open_vs_close: median |next open/close - 1|. Near 0 means the next
      bar opens where this one closed, which is what an end-of-day close does.
    - same_day_leak_auc: how well "where the close sits in today's high-low
      range" predicts next_day_up. 0.5 is no information. Far from 0.5 means
      today's high and low were recorded AFTER today's close.
    """
    p = prices.sort_values(["pair", "date"]).copy()
    by_pair = p.groupby("pair")
    p["close_vs_open"] = (p["close"] / p["open"] - 1).abs()
    p["next_open_vs_close"] = (by_pair["open"].shift(-1) / p["close"] - 1).abs()
    next_close = by_pair["close"].shift(-1)
    p["label"] = (next_close > p["close"]).astype(float)
    p.loc[next_close.isna(), "label"] = np.nan
    p["close_in_range"] = (p["close"] - p["low"]) / (p["high"] - p["low"])

    rows = []
    for year, g in p.groupby(p["date"].dt.year):
        g2 = g.dropna(subset=["label", "close_in_range"])
        rows.append({
            "year": year,
            "close_vs_open_pct": round(g["close_vs_open"].median() * 100, 4),
            "next_open_vs_close_pct": round(g["next_open_vs_close"].median() * 100, 4),
            "same_day_leak_auc": round(roc_auc_score(g2["label"], g2["close_in_range"]), 3),
        })
    return pd.DataFrame(rows)


def hourly_alignment(daily, hourly, tz="Europe/London"):
    """For each hour of the day, how close is the daily close to that hour's close?

    The hour with the smallest difference is when the daily close was taken.
    Also checks whether the daily high/low match the high/low of a full
    midnight-to-midnight day in that time zone.
    """
    rows = []
    for pair in sorted(set(daily["pair"]) & set(hourly["pair"])):
        d = daily[daily["pair"] == pair].set_index("date")
        h = hourly[hourly["pair"] == pair].copy()
        local = h["bar_start"].dt.tz_convert(tz)
        h["day"] = local.dt.tz_localize(None).dt.normalize()
        h["hour"] = local.dt.hour

        full_day = h.groupby("day").agg(high=("high", "max"), low=("low", "min"))
        m = d.join(full_day, suffixes=("", "_h"), how="inner")
        hi_lo = np.median(np.abs(np.r_[m["high"] / m["high_h"] - 1, m["low"] / m["low_h"] - 1]))

        for hour in range(24):
            at_hour = h[h["hour"] == hour].set_index("day")["close"]
            both = d[["close"]].join(at_hour.rename("hourly_close"), how="inner")
            if len(both) < 100:
                continue
            diff = (both["close"] / both["hourly_close"] - 1).abs()
            rows.append({"pair": pair, "hour_start_" + tz.split("/")[-1].lower(): hour,
                         "days": len(both), "median_close_diff_pct": round(diff.median() * 100, 4),
                         "full_day_high_low_diff_pct": round(hi_lo * 100, 4)})
    return pd.DataFrame(rows)


def daily_from_hourly(hourly, tz="Europe/London"):
    """Rebuild daily bars from hourly bars, one bar per midnight-to-midnight day in tz."""
    h = hourly.copy()
    h["date"] = h["bar_start"].dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    out = (h.sort_values("bar_start").groupby(["pair", "date"])
           .agg(open=("open", "first"), high=("high", "max"),
                low=("low", "min"), close=("close", "last")).reset_index())
    return out[out["date"].dt.day_of_week < 5]


def compare_sources(a, b, name_a="a", name_b="b"):
    """Compare two daily sources on the days they share, one row per pair.

    This is the check to run between the paid API and yfinance.
    """
    rows = []
    for pair in sorted(set(a["pair"]) & set(b["pair"])):
        x = a[a["pair"] == pair].set_index("date")
        y = b[b["pair"] == pair].set_index("date")
        start, end = max(x.index.min(), y.index.min()), min(x.index.max(), y.index.max())
        x, y = x.loc[start:end], y.loc[start:end]
        both = x.join(y, suffixes=("_a", "_b"), how="inner")
        row = {"pair": pair, "overlap_start": start.date(), "overlap_end": end.date(),
               "shared_days": len(both),
               f"only_in_{name_a}": len(x.index.difference(y.index)),
               f"only_in_{name_b}": len(y.index.difference(x.index))}
        for col in PRICE_COLS:
            diff = (both[f"{col}_a"] / both[f"{col}_b"] - 1).abs()
            row[f"{col}_median_diff_pct"] = round(diff.median() * 100, 4)
        ret_a, ret_b = both["close_a"].pct_change(), both["close_b"].pct_change()
        row["same_direction_share"] = round((np.sign(ret_a) == np.sign(ret_b))[1:].mean(), 3)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_raw_daily()
    clean = pd.read_parquet("data/clean/prices.parquet")
    hourly = pd.read_parquet("data/clean/prices_hourly.parquet")

    tables = {
        "quality_raw_daily": quality_table(raw),
        "quality_clean_daily": quality_table(clean),
        "close_timing_by_year": close_timing(clean),
        "hourly_alignment": hourly_alignment(clean, hourly),
        "yahoo_daily_vs_hourly_rebuilt": compare_sources(
            clean, daily_from_hourly(hourly), "yahoo_daily", "hourly_rebuilt"),
    }
    pd.set_option("display.width", 200)
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n=== {name}")
        if name == "hourly_alignment":
            print(table.sort_values("median_close_diff_pct").groupby("pair").head(3).to_string(index=False))
        else:
            print(table.to_string(index=False))
    print(f"\nTables saved in {OUT}/")

"""Features v2: prices + events -> features_v2.parquet, hourly -> features_hourly_v2.parquet.

Timing rule (see reports/data_validation_v2.md): on row D we may use
  - closes up to and including D,
  - high and low only up to D-1 (since 2010 Yahoo records day D's high/low
    after day D's close),
  - hourly bars that ended by D's daily close (00:00 London),
  - scheduled event dates (known in advance).
The label next_day_up is built exactly as in v1.
"""
import numpy as np
import pandas as pd

from features import label_for_one_pair

PAIRS = ["EURUSD", "GBPUSD", "USDJPY"]
CLOSE_HOUR_LONDON = 0   # Yahoo's daily close is taken at about 00:00 London

PRICE_FEATURES = [
    # returns and momentum
    "ret_1d", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5", "ret_5d", "ret_10d", "ret_20d",
    # trend, as stationary ratios and slopes (never raw moving-average levels)
    "ma_5_ratio", "ma_20_ratio", "ma_50_ratio", "ma_200_ratio", "ma_20_slope", "ma_50_slope",
    # oscillator and volatility
    "rsi_14", "vol_5", "vol_20", "vol_60", "vol_ratio_5_60",
    # range, from the PREVIOUS day's high and low
    "atr_14_pct_prev", "range_pct_prev",
    # calendar
    "day_of_week",
]
CROSS_FEATURES = ["ret_1d_EURUSD", "ret_1d_GBPUSD", "ret_1d_USDJPY", "usd_strength_1d"]
EVENT_FEATURES = ["ev_rate_today", "ev_rate_tomorrow", "ev_nfp_today", "ev_nfp_tomorrow",
                  "ev_days_to_next"]
FEATURE_COLS = PRICE_FEATURES + CROSS_FEATURES + EVENT_FEATURES
HOURLY_FEATURES = ["hr_realized_vol_24h", "hr_ret_6h"]


# --------------------------------------------------------------- prices
def price_features_one_pair(df):
    """df: one pair, sorted by date, columns date, pair, high, low, close."""
    out = df[["date", "pair"]].copy()
    close = df["close"]
    ret = close / close.shift(1) - 1

    out["ret_1d"] = ret
    for lag in [1, 2, 3, 5]:
        out[f"ret_lag{lag}"] = ret.shift(lag)
    for n in [5, 10, 20]:
        out[f"ret_{n}d"] = close / close.shift(n) - 1

    sma = {n: close.rolling(n).mean() for n in [5, 20, 50, 200]}
    for n, s in sma.items():
        out[f"ma_{n}_ratio"] = close / s - 1
    out["ma_20_slope"] = sma[20] / sma[20].shift(5) - 1
    out["ma_50_slope"] = sma[50] / sma[50].shift(10) - 1

    change = close.diff()
    wilder = dict(alpha=1 / 14, adjust=False, min_periods=14)
    avg_gain = change.clip(lower=0).ewm(**wilder).mean()
    avg_loss = (-change).clip(lower=0).ewm(**wilder).mean()
    out["rsi_14"] = 100 - 100 / (1 + avg_gain / avg_loss)

    for n in [5, 20, 60]:
        out[f"vol_{n}"] = ret.rolling(n).std()
    out["vol_ratio_5_60"] = out["vol_5"] / out["vol_60"]

    # High and low of day D are only complete after D's close, so use day D-1.
    prev_close = close.shift(1)
    true_range = pd.concat([df["high"] - df["low"],
                            (df["high"] - prev_close).abs(),
                            (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    atr = true_range.ewm(**wilder).mean()
    out["atr_14_pct_prev"] = (atr / close).shift(1)
    out["range_pct_prev"] = ((df["high"] - df["low"]) / close).shift(1)

    out["day_of_week"] = df["date"].dt.day_of_week
    return out


def cross_pair_features(prices):
    """Same-date returns of all three pairs, and one 'US dollar strength' number.

    All three pairs close at the same moment, so on date D these are known.
    USD strength: the dollar rises when EURUSD and GBPUSD fall and USDJPY rises.
    """
    wide = prices.pivot(index="date", columns="pair", values="close").sort_index()
    rets = {}
    for pair in PAIRS:
        series = wide[pair].dropna()
        rets[pair] = (series / series.shift(1) - 1).reindex(wide.index)
    out = pd.DataFrame({f"ret_1d_{p}": rets[p] for p in PAIRS})
    out["usd_strength_1d"] = (-rets["EURUSD"] - rets["GBPUSD"] + rets["USDJPY"]) / 3
    return out.reset_index()


# --------------------------------------------------------------- events
def event_features(rows, events):
    """rows: date, pair. events: date, currency, event_type, days_until_event.

    A pair is affected by events of either of its two currencies; we take the
    nearest one of each type.
    """
    out = rows[["date", "pair"]].copy()
    ev = events.copy()
    for event_type, short in [("rate_decision", "rate"), ("nfp", "nfp")]:
        days = pd.Series(np.inf, index=out.index)
        for side in [0, 1]:
            currency = out["pair"].str[3 * side:3 * side + 3]
            sub = ev[ev["event_type"] == event_type][["date", "currency", "days_until_event"]]
            merged = pd.DataFrame({"date": out["date"], "currency": currency}).merge(
                sub, on=["date", "currency"], how="left")
            days = np.fmin(days, merged["days_until_event"].fillna(np.inf).to_numpy())
        out[f"ev_{short}_today"] = (days == 0).astype(int)
        out[f"ev_{short}_tomorrow"] = (days == 1).astype(int)
        out[f"_{short}_days"] = days
    out["ev_days_to_next"] = np.minimum(out[["_rate_days", "_nfp_days"]].min(axis=1), 10).astype(int)
    return out.drop(columns=["_rate_days", "_nfp_days"])


# ---------------------------------------------------------------- build
def build_features_v2(prices, events):
    prices = prices.sort_values(["pair", "date"])
    parts = []
    for _, one_pair in prices.groupby("pair"):
        out = price_features_one_pair(one_pair)
        out["next_day_up"] = label_for_one_pair(one_pair)
        parts.append(out)
    feats = pd.concat(parts, ignore_index=True)
    feats = feats.merge(cross_pair_features(prices), on="date", how="left")
    feats = feats.merge(event_features(feats, events), on=["date", "pair"], how="left")
    # Drops: warm-up rows (200-day average), the last row of each pair (no label),
    # and the few dates where another pair has no price (no cross-pair return).
    feats = feats.dropna(subset=FEATURE_COLS + ["next_day_up"])
    feats["next_day_up"] = feats["next_day_up"].astype(int)
    cols = ["date", "pair"] + FEATURE_COLS + ["next_day_up"]
    return feats[cols].sort_values(["pair", "date"]).reset_index(drop=True)


# --------------------------------------------------------------- hourly
def hourly_features(hourly, dates_by_pair, close_hour=CLOSE_HOUR_LONDON):
    """Daily features from hourly bars, using only bars that ENDED by the daily close.

    For row (D, pair) the cutoff is D at close_hour:00 London. We take the last
    hourly bar ending at or before the cutoff, and use it with the 23 bars
    before it (24 hours of trading).
    """
    out = []
    for pair, h in hourly.sort_values("bar_start").groupby("pair"):
        h = h.copy()
        h["bar_end"] = h["bar_start"] + pd.Timedelta(hours=1)
        log_close = np.log(h["close"])
        log_ret = log_close.diff()
        h["hr_realized_vol_24h"] = np.sqrt((log_ret ** 2).rolling(24).sum())
        h["hr_ret_6h"] = log_close - log_close.shift(6)

        d = dates_by_pair[dates_by_pair["pair"] == pair][["date", "pair"]].copy()
        local_cut = (d["date"] + pd.Timedelta(hours=close_hour)).dt.tz_localize("Europe/London")
        d["cutoff"] = local_cut.dt.tz_convert("UTC")
        d = d.sort_values("cutoff")
        merged = pd.merge_asof(d, h[["bar_end"] + HOURLY_FEATURES].sort_values("bar_end"),
                               left_on="cutoff", right_on="bar_end", direction="backward")
        # Ignore dates where the last usable bar is more than 4 days old.
        stale = (merged["cutoff"] - merged["bar_end"]) > pd.Timedelta(days=4)
        merged.loc[stale, HOURLY_FEATURES] = np.nan
        out.append(merged[["date", "pair"] + HOURLY_FEATURES])
    result = pd.concat(out, ignore_index=True).dropna(subset=HOURLY_FEATURES)
    return result.sort_values(["pair", "date"]).reset_index(drop=True)


if __name__ == "__main__":
    prices = pd.read_parquet("data/clean/prices.parquet")
    events = pd.read_csv("data/clean/events.csv", parse_dates=["date"])
    features = build_features_v2(prices, events)
    features.to_parquet("data/clean/features_v2.parquet", index=False)
    print("features_v2 rows:", len(features), "| feature columns:", len(FEATURE_COLS))
    print(features.groupby("pair")["date"].agg(["min", "max", "count"]))

    hourly = pd.read_parquet("data/clean/prices_hourly.parquet")
    hf = hourly_features(hourly, features[["date", "pair"]])
    hf.to_parquet("data/clean/features_hourly_v2.parquet", index=False)
    print("features_hourly_v2 rows:", len(hf))
    print(hf.groupby("pair")["date"].agg(["min", "max", "count"]))

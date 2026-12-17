"""Leakage and contract tests for features v2, hourly features and events.

Two kinds of look-ahead are checked:
  1. using FUTURE ROWS: caught by rebuilding with the future removed;
  2. using columns of the SAME row that are recorded after the close (Yahoo's
     high/low since 2010): caught by changing them and by a leak probe.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from events import build_events, days_until
from features_v2 import (FEATURE_COLS, HOURLY_FEATURES, build_features_v2,
                         hourly_features, price_features_one_pair)

CUTOFF = pd.Timestamp("2015-06-30")


@pytest.fixture(scope="module")
def prices():
    return pd.read_parquet("data/clean/prices.parquet")


@pytest.fixture(scope="module")
def events():
    return pd.read_csv("data/clean/events.csv", parse_dates=["date"])


@pytest.fixture(scope="module")
def features(prices, events):
    return build_features_v2(prices, events)


@pytest.fixture(scope="module")
def hourly():
    return pd.read_parquet("data/clean/prices_hourly.parquet")


# ------------------------------------------------------------ contract
def test_columns_and_no_missing_values(features):
    assert list(features.columns) == ["date", "pair"] + FEATURE_COLS + ["next_day_up"]
    assert features.isna().sum().sum() == 0
    assert set(features["next_day_up"]) == {0, 1}


def test_label_is_the_next_close_of_the_same_pair(prices, features):
    p = prices.sort_values(["pair", "date"]).copy()
    p["expected"] = (p.groupby("pair")["close"].shift(-1) > p["close"]).astype(int)
    merged = features.merge(p[["date", "pair", "expected"]], on=["date", "pair"])
    assert len(merged) == len(features)
    assert (merged["next_day_up"] == merged["expected"]).all()


# --------------------------------------------- look-ahead: future rows
def test_features_do_not_change_when_the_future_is_removed(prices, events, features):
    cut = build_features_v2(prices[prices["date"] <= CUTOFF], events)
    both = cut.merge(features, on=["date", "pair"], suffixes=("_cut", "_full"))
    assert len(both) == len(cut) > 5_000
    for col in FEATURE_COLS:
        pd.testing.assert_series_equal(both[f"{col}_cut"], both[f"{col}_full"], check_names=False)


# ------------------------------------ look-ahead: same-row high and low
def test_changing_todays_high_low_does_not_change_todays_features(prices):
    one = prices[prices["pair"] == "EURUSD"].sort_values("date").reset_index(drop=True)
    i = 3000
    changed = one.copy()
    changed.loc[i, "high"] *= 1.05
    changed.loc[i, "low"] *= 0.95
    before, after = price_features_one_pair(one), price_features_one_pair(changed)
    pd.testing.assert_frame_equal(before.iloc[: i + 1], after.iloc[: i + 1])
    assert not before.iloc[i + 1].equals(after.iloc[i + 1])  # it is used, one day later


def leak_probe(values, label):
    """Distance of the single-feature AUC from 0.5 (0 = no information)."""
    return abs(roc_auc_score(label, values) - 0.5)


def test_no_single_feature_predicts_the_label_suspiciously_well(features):
    recent = features[features["date"] >= "2011-01-01"]
    for col in FEATURE_COLS:
        assert leak_probe(recent[col], recent["next_day_up"]) < 0.05, col


def test_leak_probe_catches_a_same_day_high_low_feature(prices, features):
    # Positive control: where today's close sits in today's range is a known leak.
    p = prices.copy()
    p["close_in_range"] = (p["close"] - p["low"]) / (p["high"] - p["low"])
    leaky = features.merge(p[["date", "pair", "close_in_range"]], on=["date", "pair"]).dropna()
    leaky = leaky[leaky["date"] >= "2011-01-01"]
    assert leak_probe(leaky["close_in_range"], leaky["next_day_up"]) > 0.2


# --------------------------------------------------------------- events
def test_days_until_event_counts_down_to_zero_on_the_event():
    trading = pd.bdate_range("2025-07-21", "2025-08-08")
    raw = pd.DataFrame({"event_date": pd.to_datetime(["2025-07-30"]),
                        "currency": "USD", "event_type": "rate_decision"})
    e = build_events(trading, raw).set_index("date")["days_until_event"]
    assert e["2025-07-28"] == 2 and e["2025-07-29"] == 1 and e["2025-07-30"] == 0
    assert "2025-07-31" not in e.index or np.isnan(days_until(pd.DatetimeIndex(["2025-07-31"]),
                                                              raw["event_date"]))[0]


def test_event_flags_follow_the_pair_currencies(features):
    f = features.set_index(["date", "pair"])
    # 30 July 2025: FOMC decision -> every pair contains USD
    for pair in ["EURUSD", "GBPUSD", "USDJPY"]:
        assert f.loc[(pd.Timestamp("2025-07-30"), pair), "ev_rate_today"] == 1
        assert f.loc[(pd.Timestamp("2025-07-29"), pair), "ev_rate_tomorrow"] == 1
    # 24 July 2025: ECB decision -> only EURUSD contains EUR
    assert f.loc[(pd.Timestamp("2025-07-24"), "EURUSD"), "ev_rate_today"] == 1
    assert f.loc[(pd.Timestamp("2025-07-24"), "GBPUSD"), "ev_rate_today"] == 0
    # 6 November 2025: Bank of England -> only GBPUSD
    day = pd.Timestamp("2025-11-06")
    assert [f.loc[(day, p), "ev_rate_today"] for p in ["EURUSD", "GBPUSD", "USDJPY"]] == [0, 1, 0]
    # 19 December 2025: Bank of Japan -> only USDJPY
    day = pd.Timestamp("2025-12-19")
    assert [f.loc[(day, p), "ev_rate_today"] for p in ["EURUSD", "GBPUSD", "USDJPY"]] == [0, 0, 1]


def test_calendar_has_only_scheduled_events():
    raw = pd.read_csv("data/raw/calendar/events_raw.csv", parse_dates=["event_date"])
    emergency = [("EUR", "2008-10-08"), ("GBP", "2008-10-08"), ("GBP", "2020-03-11"),
                 ("GBP", "2020-03-19"), ("JPY", "2020-03-16"), ("JPY", "2010-08-30")]
    for currency, day in emergency:
        hit = raw[(raw["currency"] == currency) & (raw["event_date"] == day)]
        assert hit.empty, (currency, day)
    assert set(raw["currency"]) == {"USD", "EUR", "GBP", "JPY"}


# --------------------------------------------------------------- hourly
def test_hourly_features_ignore_bars_after_the_daily_close(hourly):
    dates = pd.DataFrame({"date": pd.to_datetime(["2025-07-15", "2026-01-15"]), "pair": "EURUSD"})
    base = hourly_features(hourly, dates)
    for day in dates["date"]:
        cutoff = day.tz_localize("Europe/London").tz_convert("UTC")
        bar_end = hourly["bar_start"] + pd.Timedelta(hours=1)
        after = hourly.copy()
        after.loc[bar_end > cutoff, ["open", "high", "low", "close"]] *= 1.10
        pd.testing.assert_frame_equal(base, hourly_features(after, dates))

        before = hourly.copy()
        last_used = (hourly["pair"] == "EURUSD") & (bar_end <= cutoff)
        before.loc[before[last_used].index[-1], "close"] *= 1.01
        changed = hourly_features(before, dates)
        assert not changed.loc[changed["date"] == day, HOURLY_FEATURES].equals(
            base.loc[base["date"] == day, HOURLY_FEATURES])


def test_summer_cutoff_is_23_utc_and_winter_cutoff_is_00_utc():
    summer = pd.Timestamp("2025-07-15").tz_localize("Europe/London").tz_convert("UTC")
    winter = pd.Timestamp("2026-01-15").tz_localize("Europe/London").tz_convert("UTC")
    assert (summer.day, summer.hour) == (14, 23)
    assert (winter.day, winter.hour) == (15, 0)

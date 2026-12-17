"""Economic calendar -> data/clean/events.csv (shared contract).

Columns: date, currency, event_type, days_until_event
One row per trading date and per (currency, event_type). days_until_event is
the number of weekdays until the next scheduled event of that type:
0 = the event is on this date, 1 = the next weekday, and so on.

No look-ahead: event DATES are published months in advance, so knowing on day
D that an event is coming is allowed. Released numbers (for example the NFP
figure) are never used.
"""
import numpy as np
import pandas as pd

RAW = "data/raw/calendar/events_raw.csv"


def next_weekday(dates):
    """Move a weekend date to the following Monday; weekdays are unchanged."""
    dates = pd.to_datetime(pd.Series(dates))
    shift = (7 - dates.dt.day_of_week).where(dates.dt.day_of_week >= 5, 0)
    return dates + pd.to_timedelta(shift, unit="D")


def days_until(dates, event_dates):
    """For each date, weekdays until the first event on or after it (NaN if none)."""
    dates = pd.DatetimeIndex(dates)
    events = np.sort(pd.DatetimeIndex(next_weekday(event_dates)).unique().values)
    pos = np.searchsorted(events, dates.values, side="left")
    out = np.full(len(dates), np.nan)
    has_next = pos < len(events)
    starts = dates.values[has_next].astype("datetime64[D]")
    ends = events[pos[has_next]].astype("datetime64[D]")
    out[has_next] = np.busday_count(starts, ends)
    return out


def build_events(trading_dates, raw_events):
    rows = []
    for (currency, event_type), g in raw_events.groupby(["currency", "event_type"]):
        rows.append(pd.DataFrame({
            "date": pd.DatetimeIndex(trading_dates),
            "currency": currency,
            "event_type": event_type,
            "days_until_event": days_until(trading_dates, g["event_date"]),
        }))
    out = pd.concat(rows, ignore_index=True).dropna(subset=["days_until_event"])
    out["days_until_event"] = out["days_until_event"].astype(int)
    return out.sort_values(["date", "currency", "event_type"]).reset_index(drop=True)


if __name__ == "__main__":
    prices = pd.read_parquet("data/clean/prices.parquet")
    raw = pd.read_csv(RAW, parse_dates=["event_date"])
    trading_dates = np.sort(prices["date"].unique())
    events = build_events(trading_dates, raw)
    events.to_csv("data/clean/events.csv", index=False, date_format="%Y-%m-%d")
    print("rows:", len(events))
    print(events.groupby(["currency", "event_type"])["days_until_event"]
          .agg(days_with_event=lambda s: int((s == 0).sum()), max_wait="max"))

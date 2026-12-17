"""Download hourly bars from Yahoo into data/raw/hourly/.

Stand-in for the paid API until it is available. Yahoo only serves hourly
bars for the last 730 days, so the start date depends on the day this runs.
The downloaded files are committed, so everyone uses the same snapshot and
nobody needs to run this again.
"""
import time

import pandas as pd
import yfinance as yf

TICKERS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]
END = pd.Timestamp("2026-12-01")  # fixed end, excluded
MAX_DAYS_BACK = 728               # Yahoo refuses hourly requests older than 730 days


def download_one(ticker, start, end, attempts=5):
    """Yahoo often returns nothing when called quickly, so wait and retry."""
    for attempt in range(attempts):
        df = yf.download(ticker, start=start, end=end, interval="1h",
                         group_by="ticker", auto_adjust=True, progress=False)
        if len(df) > 0:
            return df
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"No hourly data returned for {ticker}")


if __name__ == "__main__":
    start = pd.Timestamp.now().normalize() - pd.Timedelta(days=MAX_DAYS_BACK)
    for ticker in TICKERS:
        name = ticker.split("=")[0]
        df = download_one(ticker, start, END)
        df.to_csv(f"data/raw/hourly/{name}.csv")
        print(f"{name}: {len(df)} bars, {df.index.min()} to {df.index.max()}")
        time.sleep(5)

"""Clean the hourly bars: data/raw/hourly/*.csv -> data/clean/prices_hourly.parquet.

Hourly bars are only used to build daily features. Each row is one bar:
`bar_start` is when the hour began, in UTC. The bar ends one hour later.
"""
import pandas as pd

PAIRS = ["EURUSD", "GBPUSD", "USDJPY"]
PRICE_COLS = ["open", "high", "low", "close"]


def load_raw_hourly(pair, folder="data/raw/hourly"):
    df = pd.read_csv(f"{folder}/{pair}.csv", header=[0, 1], index_col=0)
    df.columns = df.columns.droplevel(0)
    df.columns = df.columns.str.lower()
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "bar_start"
    df = df.reset_index()
    df.insert(1, "pair", pair)
    return df[["bar_start", "pair"] + PRICE_COLS]


def clean_hourly(df):
    """Same checks as the daily cleaning, minus the ones that need whole days."""
    report = {"raw": len(df)}
    df = df.sort_values(["pair", "bar_start"])

    dup = df.duplicated(subset=["pair", "bar_start"])
    missing = df[PRICE_COLS].isna().any(axis=1)
    not_positive = (df[PRICE_COLS] <= 0).any(axis=1)
    bad = dup | missing | not_positive
    report.update(duplicates=int(dup.sum()), missing=int(missing.sum()),
                  not_positive=int(not_positive.sum()))
    df = df[~bad].copy()

    # Widen high and low so they contain open and close (no price is invented).
    broken = (df["high"] < df[PRICE_COLS].max(axis=1)) | (df["low"] > df[PRICE_COLS].min(axis=1))
    report["ohlc_repaired"] = int(broken.sum())
    df["high"] = df[PRICE_COLS].max(axis=1)
    df["low"] = df[PRICE_COLS].min(axis=1)

    report["clean"] = len(df)
    return df.reset_index(drop=True), report


if __name__ == "__main__":
    raw = pd.concat([load_raw_hourly(pair) for pair in PAIRS], ignore_index=True)
    hourly, report = clean_hourly(raw)
    hourly.to_parquet("data/clean/prices_hourly.parquet", index=False)
    print(report)
    print(hourly.groupby("pair")["bar_start"].agg(["min", "max", "count"]))

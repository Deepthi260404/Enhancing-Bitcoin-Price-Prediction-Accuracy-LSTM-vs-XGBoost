"""Bitcoin OHLCV data loading with on-disk caching."""
from __future__ import annotations

import os

import pandas as pd
import yfinance as yf

CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "btc_usd_daily.csv")


def download_btc(start: str = "2015-01-01", end: str | None = None) -> pd.DataFrame:
    raw = yf.download("BTC-USD", start=start, end=end, progress=False, auto_adjust=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"
    return df.dropna()


def load_btc(start: str = "2015-01-01", end: str | None = None, refresh: bool = False) -> pd.DataFrame:
    """Return daily BTC-USD OHLCV, downloading once and caching to CSV."""
    if not refresh and os.path.exists(CACHE_PATH):
        df = pd.read_csv(CACHE_PATH, index_col="Date", parse_dates=True)
        return df.loc[start:end] if end else df.loc[start:]

    df = download_btc(start=start, end=end)
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    df.to_csv(CACHE_PATH)
    return df

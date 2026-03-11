from __future__ import annotations

import pandas as pd
import yfinance as yf


def fetch_price_data(ticker: str, period: str = "3y", interval: str = "1d") -> pd.DataFrame:
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Ticker is required.")

    df = yf.download(
        tickers=symbol,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=True,
        threads=False,
    )

    if df.empty:
        raise ValueError(f"No data returned for {symbol}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required_cols = {"Open", "High", "Low", "Close", "Volume"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in downloaded data: {sorted(missing)}")

    clean = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    clean = clean.dropna()

    if clean.index.tz is not None:
        clean.index = clean.index.tz_localize(None)

    clean.index.name = "Date"
    return clean

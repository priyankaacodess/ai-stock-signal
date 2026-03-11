from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "return_1d",
    "ma_5_ratio",
    "ma_10_ratio",
    "ma_20_ratio",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "volume_chg_1d",
    "volume_zscore_20",
    "volatility_10",
    "momentum_5",
]


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()

    frame["return_1d"] = frame["Close"].pct_change()

    frame["ma_5"] = frame["Close"].rolling(5).mean()
    frame["ma_10"] = frame["Close"].rolling(10).mean()
    frame["ma_20"] = frame["Close"].rolling(20).mean()

    frame["ma_5_ratio"] = frame["Close"] / frame["ma_5"] - 1
    frame["ma_10_ratio"] = frame["Close"] / frame["ma_10"] - 1
    frame["ma_20_ratio"] = frame["Close"] / frame["ma_20"] - 1

    frame["rsi_14"] = calculate_rsi(frame["Close"], period=14)

    ema_12 = frame["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = frame["Close"].ewm(span=26, adjust=False).mean()
    frame["macd"] = ema_12 - ema_26
    frame["macd_signal"] = frame["macd"].ewm(span=9, adjust=False).mean()
    frame["macd_hist"] = frame["macd"] - frame["macd_signal"]

    frame["volume_chg_1d"] = frame["Volume"].pct_change()
    volume_mean_20 = frame["Volume"].rolling(20).mean()
    volume_std_20 = frame["Volume"].rolling(20).std().replace(0, np.nan)
    frame["volume_zscore_20"] = (frame["Volume"] - volume_mean_20) / volume_std_20

    frame["volatility_10"] = frame["return_1d"].rolling(10).std()
    frame["momentum_5"] = frame["Close"].pct_change(periods=5)

    frame["target_return_1d"] = frame["Close"].pct_change().shift(-1)
    frame["target_up"] = (frame["target_return_1d"] > 0).astype(int)

    return frame


def training_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=FEATURE_COLUMNS + ["target_up"]).copy()


def latest_feature_row(df: pd.DataFrame) -> pd.DataFrame:
    candidates = df.dropna(subset=FEATURE_COLUMNS)
    if candidates.empty:
        raise ValueError("Not enough data to build latest feature row.")
    return candidates.iloc[[-1]].copy()

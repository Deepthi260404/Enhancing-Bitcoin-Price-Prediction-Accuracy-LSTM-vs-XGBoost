"""Feature engineering for next-day Bitcoin return forecasting.

Target is the next-day log return, not the raw price: modelling the price level
directly lets any model score well by echoing today's close, which hides real
predictive skill.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "target_logret"


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def build_features(df: pd.DataFrame, lags: int = 7) -> pd.DataFrame:
    """Add technical / lag features and the next-day log-return target.

    Every feature is computed from information available at the close of day t;
    the target is the log return realised between day t and day t+1.
    """
    out = pd.DataFrame(index=df.index)
    close = df["Close"]

    out["close"] = close
    out["logret"] = np.log(close).diff()

    for lag in range(1, lags + 1):
        out[f"logret_lag{lag}"] = out["logret"].shift(lag)

    for window in (5, 10, 21):
        out[f"ret_mean{window}"] = out["logret"].rolling(window).mean()
        out[f"volatility{window}"] = out["logret"].rolling(window).std()
        out[f"sma_ratio{window}"] = close / close.rolling(window).mean() - 1

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["macd"] = macd / close
    out["macd_signal"] = macd.ewm(span=9, adjust=False).mean() / close
    out["rsi14"] = _rsi(close) / 100

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["bb_position"] = (close - bb_mid) / (2 * bb_std)

    high_low = (df["High"] - df["Low"]) / close
    out["range_pct"] = high_low
    out["range_mean5"] = high_low.rolling(5).mean()
    out["close_position"] = (close - df["Low"]) / (df["High"] - df["Low"]).replace(0, np.nan)

    volume = df["Volume"].replace(0, np.nan)
    out["volume_change"] = np.log(volume).diff()
    out["volume_ratio"] = volume / volume.rolling(21).mean() - 1

    out["dow"] = out.index.dayofweek / 6

    out[TARGET] = out["logret"].shift(-1)
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in (TARGET, "close")]


def chronological_split(
    frame: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split in time order so no future information leaks into training."""
    n = len(frame)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return frame.iloc[:i_train], frame.iloc[i_train:i_val], frame.iloc[i_val:]


def make_sequences(
    features: np.ndarray, target: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Turn a 2-D feature matrix into (samples, window, features) LSTM input."""
    xs, ys = [], []
    for i in range(window - 1, len(features)):
        xs.append(features[i - window + 1 : i + 1])
        ys.append(target[i])
    return np.asarray(xs, dtype="float32"), np.asarray(ys, dtype="float32")

"""LSTM, XGBoost and baseline forecasters for next-day BTC log returns."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from xgboost import XGBRegressor

SEED = 42


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_lstm(window: int, n_features: int, units: int = 64, dropout: float = 0.2,
               learning_rate: float = 1e-3) -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(window, n_features)),
            keras.layers.LSTM(units, return_sequences=True),
            keras.layers.Dropout(dropout),
            keras.layers.LSTM(units // 2),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=keras.losses.Huber(), metrics=["mae"])
    return model


def train_lstm(x_train, y_train, x_val, y_val, epochs: int = 150, batch_size: int = 32,
               verbose: int = 0, **kwargs) -> keras.Model:
    model = build_lstm(x_train.shape[1], x_train.shape[2], **kwargs)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-5),
    ]
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=verbose,
    )
    return model


def train_xgboost(x_train, y_train, x_val, y_val, **overrides) -> XGBRegressor:
    params: dict = {
        "n_estimators": 2000,
        "learning_rate": 0.01,
        "max_depth": 4,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "reg:squarederror",
        "early_stopping_rounds": 100,
        "random_state": SEED,
        "n_jobs": -1,
    }
    params.update(overrides)
    model = XGBRegressor(**params)
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    return model


def naive_forecast(y_true: np.ndarray) -> np.ndarray:
    """Random-walk baseline: tomorrow's price equals today's, i.e. zero return."""
    return np.zeros_like(y_true)

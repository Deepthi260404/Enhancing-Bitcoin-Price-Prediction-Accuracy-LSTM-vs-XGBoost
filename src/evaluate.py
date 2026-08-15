"""Accuracy metrics and plots for the LSTM vs XGBoost comparison."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def price_from_logret(last_close: np.ndarray, logret: np.ndarray) -> np.ndarray:
    """Reconstruct the day t+1 price forecast from day t close and predicted return."""
    return last_close * np.exp(logret)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAE": float(np.mean(np.abs(err))),
        "MAPE_%": float(np.mean(np.abs(err / y_true)) * 100),
        "R2": float(1 - np.sum(err**2) / np.sum((y_true - y_true.mean()) ** 2)),
    }


def directional_accuracy(true_ret: np.ndarray, pred_ret: np.ndarray) -> float:
    """Share of days whose up/down direction is called correctly.

    A forecast of exactly zero (the random-walk baseline) takes no directional
    view, so it scores NaN rather than 0.
    """
    if np.all(pred_ret == 0):
        return float("nan")
    mask = true_ret != 0
    return float(np.mean(np.sign(pred_ret[mask]) == np.sign(true_ret[mask])) * 100)


def evaluate(name: str, true_price, pred_price, true_ret, pred_ret) -> dict[str, float]:
    row = {"model": name}
    row.update(regression_metrics(np.asarray(true_price), np.asarray(pred_price)))
    row["DirAcc_%"] = directional_accuracy(np.asarray(true_ret), np.asarray(pred_ret))
    row["Return_RMSE"] = float(np.sqrt(np.mean((np.asarray(pred_ret) - np.asarray(true_ret)) ** 2)))
    return row


def plot_predictions(dates, true_price, preds: dict[str, np.ndarray], path: str) -> None:
    plt.figure(figsize=(13, 6))
    plt.plot(dates, true_price, label="Actual", color="black", linewidth=1.6)
    for name, values in preds.items():
        plt.plot(dates, values, label=name, linewidth=1.1, alpha=0.85)
    plt.title("BTC-USD next-day close: actual vs predicted (test set)")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_metric_bars(metrics: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric in zip(axes, ["RMSE", "MAPE_%", "DirAcc_%"]):
        values = metrics[metric].fillna(0)
        ax.bar(metrics["model"], values, color=["#888", "#1f77b4", "#d62728", "#2ca02c"][: len(metrics)])
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
    axes[2].axhline(50, color="black", linestyle="--", linewidth=1)
    fig.suptitle("Model accuracy comparison (lower RMSE/MAPE is better, higher DirAcc is better)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_error_distribution(dates, errors: dict[str, np.ndarray], path: str) -> None:
    plt.figure(figsize=(13, 5))
    for name, err in errors.items():
        plt.plot(dates, err, label=f"{name} (abs % error)", linewidth=1.0, alpha=0.85)
    plt.title("Absolute percentage error over the test period")
    plt.xlabel("Date")
    plt.ylabel("APE (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()

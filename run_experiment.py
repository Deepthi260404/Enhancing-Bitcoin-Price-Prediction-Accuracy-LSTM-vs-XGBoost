"""Compare LSTM and XGBoost for next-day Bitcoin price prediction.

Both models are trained on identical features, an identical chronological split
and an identical target (next-day log return), then scored on reconstructed
prices so the accuracy numbers are directly comparable. A random-walk baseline
and an LSTM+XGBoost blend are included as reference points.

Usage:
    python run_experiment.py --start 2015-01-01 --window 30
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

from src import evaluate as ev
from src.data import load_btc
from src.features import (
    TARGET,
    build_features,
    chronological_split,
    feature_columns,
    make_sequences,
)
from src.models import naive_forecast, set_seeds, train_lstm, train_xgboost

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2015-01-01", help="first date of history to use")
    p.add_argument("--end", default=None, help="last date of history to use")
    p.add_argument("--window", type=int, default=30, help="LSTM lookback length in days")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--refresh", action="store_true", help="re-download prices instead of using the CSV cache")
    p.add_argument("--verbose", type=int, default=0, help="Keras verbosity")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    set_seeds()

    prices = load_btc(start=args.start, end=args.end, refresh=args.refresh)
    frame = build_features(prices)
    cols = feature_columns(frame)
    train, val, test = chronological_split(frame)
    print(f"rows={len(frame)} features={len(cols)} train={len(train)} val={len(val)} test={len(test)}")
    print(f"test period: {test.index[0].date()} -> {test.index[-1].date()}")

    scaler = StandardScaler().fit(train[cols].values)
    x_all = scaler.transform(frame[cols].values)
    y_all = frame[TARGET].values.astype("float32")

    # Tabular views for XGBoost.
    n_train, n_val = len(train), len(val)
    x_tr, y_tr = x_all[:n_train], y_all[:n_train]
    x_va, y_va = x_all[n_train : n_train + n_val], y_all[n_train : n_train + n_val]
    x_te, y_te = x_all[n_train + n_val :], y_all[n_train + n_val :]

    # Sequence views for the LSTM. Sequences are cut from the full array and then
    # assigned to a split by the index of their final (prediction) day, so the
    # test sequences may look back into validation days without training on them.
    seq_x, seq_y = make_sequences(x_all, y_all, args.window)
    seq_end = np.arange(args.window - 1, len(x_all))
    is_train = seq_end < n_train
    is_val = (seq_end >= n_train) & (seq_end < n_train + n_val)
    is_test = seq_end >= n_train + n_val

    print("training LSTM ...")
    lstm = train_lstm(
        seq_x[is_train],
        seq_y[is_train],
        seq_x[is_val],
        seq_y[is_val],
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=args.verbose,
    )
    lstm_test = lstm.predict(seq_x[is_test], verbose=0).ravel()
    lstm_val = lstm.predict(seq_x[is_val], verbose=0).ravel()

    print("training XGBoost ...")
    xgb = train_xgboost(x_tr, y_tr, x_va, y_va)
    xgb_test = xgb.predict(x_te)
    xgb_val = xgb.predict(x_va)
    print(f"XGBoost best iteration: {xgb.best_iteration}")

    # Blend weight picked on validation only.
    weights = np.linspace(0, 1, 21)
    val_rmse = [np.sqrt(np.mean((w * lstm_val + (1 - w) * xgb_val - y_va) ** 2)) for w in weights]
    w_star = float(weights[int(np.argmin(val_rmse))])
    blend_test = w_star * lstm_test + (1 - w_star) * xgb_test
    print(f"blend weight on LSTM (chosen on validation): {w_star:.2f}")

    last_close = test["close"].values
    true_price = last_close * np.exp(y_te)
    dates = test.index

    predictions = {
        "Naive (random walk)": naive_forecast(y_te),
        "LSTM": lstm_test,
        "XGBoost": xgb_test,
        f"Blend (LSTM {w_star:.0%})": blend_test,
    }
    price_preds = {name: ev.price_from_logret(last_close, ret) for name, ret in predictions.items()}

    metrics = pd.DataFrame(
        [ev.evaluate(name, true_price, price_preds[name], y_te, ret) for name, ret in predictions.items()]
    )
    metrics.to_csv(os.path.join(RESULTS, "metrics.csv"), index=False)
    print("\n" + metrics.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    # Is the LSTM/XGBoost gap distinguishable from noise?
    se_lstm = (price_preds["LSTM"] - true_price) ** 2
    se_xgb = (price_preds["XGBoost"] - true_price) ** 2
    t_stat, p_value = stats.ttest_rel(se_lstm, se_xgb)
    print(f"\npaired t-test on squared errors (LSTM vs XGBoost): t={t_stat:.3f}, p={p_value:.4f}")

    ev.plot_predictions(dates, true_price, price_preds, os.path.join(RESULTS, "predictions.png"))
    ev.plot_metric_bars(metrics, os.path.join(RESULTS, "metric_comparison.png"))
    ev.plot_error_distribution(
        dates,
        {n: np.abs(p - true_price) / true_price * 100 for n, p in price_preds.items() if n != "Naive (random walk)"},
        os.path.join(RESULTS, "error_over_time.png"),
    )

    importance = (
        pd.Series(xgb.feature_importances_, index=cols).sort_values(ascending=False).head(15)
    )
    importance.to_csv(os.path.join(RESULTS, "xgb_feature_importance.csv"), header=["gain"])
    print("\ntop XGBoost features:\n" + importance.to_string())

    pd.DataFrame({"date": dates, "actual": true_price, **price_preds}).to_csv(
        os.path.join(RESULTS, "test_predictions.csv"), index=False
    )
    with open(os.path.join(RESULTS, "run_config.json"), "w") as fh:
        json.dump(
            {
                "start": args.start,
                "end": args.end,
                "window": args.window,
                "n_features": len(cols),
                "train_rows": len(train),
                "val_rows": len(val),
                "test_rows": len(test),
                "test_start": str(dates[0].date()),
                "test_end": str(dates[-1].date()),
                "blend_weight_lstm": w_star,
                "lstm_vs_xgb_paired_t_p_value": float(p_value),
            },
            fh,
            indent=2,
        )
    print(f"\nartifacts written to {RESULTS}")


if __name__ == "__main__":
    main()

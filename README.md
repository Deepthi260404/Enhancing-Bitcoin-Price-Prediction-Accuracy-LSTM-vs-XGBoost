# Enhancing Bitcoin price prediction accuracy: LSTM vs XGBoost

A reproducible, leakage-free comparison of an LSTM and an XGBoost regressor on
next-day BTC-USD prediction, with a random-walk baseline and an ensemble blend.

## Quick start

```bash
pip install -r requirements.txt
python run_experiment.py                 # daily BTC-USD from 2015-01-01
python run_experiment.py --window 60 --epochs 200
```

Artifacts land in `results/`: `metrics.csv`, `test_predictions.csv`,
`xgb_feature_importance.csv`, `run_config.json`, and three PNG charts.

## Experimental design

| Choice | Value | Why |
| --- | --- | --- |
| Data | Daily BTC-USD OHLCV from Yahoo Finance (~4,200 rows), cached to `data/` | Free, long history, includes volume |
| Target | Next-day **log return**, prices reconstructed as `close_t * exp(pred)` | See "the price-level trap" below |
| Features | 27: lagged returns, rolling mean/volatility, SMA ratios, MACD, RSI-14, Bollinger position, intraday range, volume dynamics, day-of-week | Identical inputs for both models |
| Split | Chronological 70/15/15 (train/val/test), no shuffling | Time-series data; random splits leak the future |
| Scaling | `StandardScaler` fit on the training window only | Prevents test statistics leaking into training |
| Selection | LSTM early-stops on validation loss; XGBoost early-stops on validation RMSE; blend weight chosen on validation | Test set is touched only once, for scoring |

LSTM: 2 stacked layers (64 → 32 units) with dropout, Huber loss, Adam,
`ReduceLROnPlateau`, 30-day lookback. XGBoost: 2,000 trees max, depth 4,
lr 0.01, subsample/colsample 0.8, L1+L2 regularisation.

## Results (test period 2024-11-19 → 2026-08-14, 634 days)

| Model | RMSE (USD) | MAE (USD) | MAPE % | R² | Directional acc. % |
| --- | --- | --- | --- | --- | --- |
| Naive (random walk) | **2,011** | **1,438** | **1.614** | 0.9869 | n/a |
| LSTM | 2,021 | 1,451 | 1.628 | 0.9867 | 47.8 |
| XGBoost | 2,020 | 1,448 | 1.627 | 0.9868 | 49.4 |
| Blend (30% LSTM) | 2,020 | 1,448 | 1.626 | 0.9868 | 50.0 |

Paired t-test on squared errors, LSTM vs XGBoost: t = 0.21, p = 0.83.

### What this says

1. **LSTM and XGBoost are statistically indistinguishable here** (p = 0.83). Any
   claim that one "wins" on this data at this horizon is within run-to-run noise;
   re-seeding moves the gap in either direction.
2. **Neither beats the random walk.** Both models land within ~0.5% of the naive
   RMSE and both sit at or below 50% directional accuracy — i.e. no exploitable
   edge from daily OHLCV technical features alone. This is the expected outcome
   for a near-efficient, high-noise market at a one-day horizon.
3. The blend improves RMSE by ~0.3 USD out of 2,020 — noise. Ensembling adds
   nothing when the components carry no signal.
4. XGBoost leans on short-horizon mean-reversion features (`sma_ratio5`,
   `bb_position`, `logret`), but stops improving after ~30 boosting rounds —
   another sign the signal-to-noise ratio is very low.

### The price-level trap

Most write-ups reporting "99% accurate LSTM Bitcoin prediction" train on the raw
price level. A model then learns the identity `price_{t+1} ≈ price_t` and posts a
1–2% MAPE that looks excellent — but the naive baseline in the table above gets
the same 1.61% MAPE with zero learning. Reporting price-level MAPE without that
baseline measures the autocorrelation of the price series, not forecasting skill.
This repo therefore trains on returns and always prints the baseline.

## Honest ways to actually enhance accuracy

Ranked by expected payoff, given the results above:

- **Change the target**, not the architecture: direction classification with a
  confidence threshold, or volatility (which *is* strongly predictable — GARCH-style
  clustering shows up clearly in the features here).
- **Add information the price series does not contain**: on-chain metrics
  (exchange flows, active addresses, MVRV), funding rates and open interest,
  order-book imbalance, ETF flows, sentiment.
- **Go intraday.** Microstructure effects at 1m–1h horizons carry far more
  predictable structure than daily closes.
- **Walk-forward retraining** with an expanding window instead of one fixed split,
  so the model tracks regime changes; report the distribution of fold metrics.
- Only then tune architecture (attention/Transformer, CNN-LSTM, deeper stacks).

## Layout

```
run_experiment.py     pipeline: load -> features -> split -> train both -> score -> plot
src/data.py           Yahoo Finance download + CSV cache
src/features.py       indicators, target construction, chronological split, sequencing
src/models.py         LSTM, XGBoost, random-walk baseline
src/evaluate.py       metrics (RMSE/MAE/MAPE/R2/directional) and charts
results/              metrics, per-day predictions, charts
```

Seeds are fixed (`SEED = 42`), but TensorFlow CPU kernels are not bit-deterministic,
so LSTM numbers move by a few USD of RMSE between runs — smaller than the gap
being measured, which is precisely the point of item 1 above.

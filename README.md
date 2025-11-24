# Advanced Time Series Forecasting with Attention-Based Transformers

This project implements an end-to-end pipeline for multivariate time series forecasting
using an attention-based Transformer model. It matches the assignment requirements:

- Programmatically generate a **non-stationary multivariate time series dataset**
  with at least 5 exogenous features and 1 target variable.
- Implement a **sequence-to-sequence Transformer** forecaster with:
  - input embeddings
  - sinusoidal positional encodings
  - encoder/decoder stacks with multi-head self-attention
- Train the model with a warm-up learning rate schedule and tuned hyperparameters
  (sequence length, number of heads, layers, and dropout).
- Evaluate long-horizon forecasts against a classical baseline (ARIMA) using
  metrics such as MAE and RMSE on a held-out test set.
- Provide a report template summarising model design, strengths/weaknesses,
  and implementation challenges.

## Project Structure

- `src/data_generator.py` – synthetic multivariate time series generator.
- `src/dataset.py` – PyTorch Dataset/DataLoader utilities (encoder-decoder windows).
- `src/transformer_model.py` – Transformer forecaster + positional encoding.
- `src/train_transformer.py` – training loop, scheduler, validation, and testing.
- `src/baseline_arima.py` – ARIMA baseline for the target series.
- `src/metrics.py` – MAE, RMSE, MAPE utilities.
- `data/synthetic_multivariate.csv` – example generated dataset.
- `outputs/` – directory for saved models and metrics.
- `report/report.md` – report template matching deliverables.

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Generate / regenerate dataset:

```bash
python src/data_generator.py --length 2000 --freq H --output data/synthetic_multivariate.csv
```

3. Train Transformer model:

```bash
python src/train_transformer.py \
  --data-path data/synthetic_multivariate.csv \
  --input-length 96 \
  --forecast-horizon 48 \
  --d-model 64 \
  --n-head 4 \
  --num-encoder-layers 2 \
  --num-decoder-layers 2
```

4. Run ARIMA baseline:

```bash
python src/baseline_arima.py \
  --data-path data/synthetic_multivariate.csv \
  --forecast-horizon 48
```

All metrics and trained weights are saved under `outputs/`.
You can extend the provided report for your final submission.

# Predicting Microsoft (MSFT) stock prices

6BUIS017W CRM & CM With Business Intelligence, Coursework 2 (Task A code and data).
Author: Pelin Cocelli

The code predicts the next trading day's adjusted closing price of Microsoft using
a linear regression (MA20, MA50) and a random forest (MA20, EMA20, MA50, RSI14),
and compares both with a naive baseline (tomorrow's price equals today's).

## Data

| Item | Detail |
| --- | --- |
| Source | Yahoo Finance chart API (query1.finance.yahoo.com), daily interval |
| Extraction date | 30 November 2026 |
| Range | 4 January 2021 to 31 December 2025 (1,255 trading days) |
| Price field | Adj Close (adjusted for dividends and splits) |
| File | `data/msft_daily.csv` (details in `data/extraction_info.txt`) |

`get_data.py` downloads the same series with the `yfinance` package, which reads the
same Yahoo Finance endpoint. Adjusted prices are revised by Yahoo after each new
dividend, so a fresh download can differ slightly from the committed CSV. Use the
committed CSV to reproduce the report's numbers exactly.

## How to run

```
pip install -r requirements.txt
python msft_analysis.py
```

Optional, to download the data again: `python get_data.py`

The analysis takes about two minutes, mostly the random forest grid search.

## Outputs

Running `msft_analysis.py` recreates the `figures/` folder and every file in `outputs/`.
The five figures and the summary outputs are committed here.

| Path | Contents |
| --- | --- |
| `outputs/results.json` | Every number quoted in the report |
| `outputs/model_comparison.csv` | MAE, RMSE and R2 for every model |
| `outputs/a1_yearly_summary.csv` | A1 yearly returns, ranges and volatility |
| `outputs/a2_sample_dataset.csv` | First and last five rows of the modelling dataset |
| `outputs/a7_rf_cv_results.csv` | Random forest grid search results |
| `outputs/a7_quarterly_mae.csv` | Test MAE by quarter |
| `figures/a1_price_series.png` | A1 five year price chart with volatility |
| `figures/a2_indicators.png` | A2 price with MA20, EMA20, MA50 and RSI14 |
| `figures/a5_lr_vs_actual.png` | A5 linear regression vs actual, 2025 |
| `figures/a7_rf_vs_actual.png` | A7 random forest vs actual, 2025 |
| `figures/a7_all_models.png` | A7 all models on the same test period |
| `outputs/model_dataset.csv`, `outputs/test_predictions.csv` | Full dataset and daily test predictions (created on run) |

## Reproducibility

* Python 3.13.18, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, matplotlib 3.11.2
* Random seed 42 (NumPy and every random forest)
* Chronological split: training targets up to 31 December 2024 (955 rows),
  test targets in 2025 (250 rows)
* Random forest tuning uses 5 fold `TimeSeriesSplit` on training rows only

## Results (test period 2025)

| Model | MAE (USD) | RMSE (USD) | R2 |
| --- | --- | --- | --- |
| Naive baseline | 4.47 | 6.47 | 0.984 |
| Linear regression (MA20, MA50) | 11.56 | 15.25 | 0.909 |
| Random forest (MA20, EMA20, MA50, RSI14) | 41.80 | 50.78 | −0.011 |

"""
6BUIS017W Coursework 2, Task A
Predicting Microsoft (MSFT) next trading day prices with linear regression
and a random forest.

Usage:
    python get_data.py        (only needed once, creates data/msft_daily.csv)
    python msft_analysis.py   (runs A1 to A7, saves figures and outputs)
"""
import json
import platform
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# Settings
SEED = 42
np.random.seed(SEED)

BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "msft_daily.csv"
FIG_DIR = BASE / "figures"
OUT_DIR = BASE / "outputs"
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

PRICE_FIELD = "Adj Close"

# Split rule: a row belongs to the training set if its TARGET date (the next
# trading day) falls on or before this date. Rows whose target date falls in
# 2025 form the test set, so no training label comes from the test period.
TRAIN_TARGET_END = pd.Timestamp(2024, 12, 31)

LR_FEATURES = ["MA20", "MA50"]
RF_FEATURES = ["MA20", "EMA20", "MA50", "RSI14"]

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10})
results = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)


def metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def direction_accuracy(current, actual_next, predicted_next):
    """Share of days where the model gets the sign of the next day move right."""
    actual_up = np.asarray(actual_next) > np.asarray(current)
    predicted_up = np.asarray(predicted_next) > np.asarray(current)
    return float(np.mean(actual_up == predicted_up))


# ============================================================
# Data loading and cleaning
# ============================================================
raw = pd.read_csv(DATA_FILE, parse_dates=["Date"], index_col="Date").sort_index()
n_rows_in_file = len(raw)
n_dupes = int(raw.index.duplicated().sum())
raw = raw[~raw.index.duplicated(keep="first")]
n_missing = int(raw[PRICE_FIELD].isna().sum())

# Missing prices are dropped, never filled. Forward filling would invent a day
# with a zero return and interpolation would borrow a future price.
df = raw[[PRICE_FIELD]].dropna().rename(columns={PRICE_FIELD: "Price"})

# Weekends and exchange holidays are absent from the file and are not filled,
# so every rolling window below counts trading days, not calendar days.
all_weekdays = pd.bdate_range(df.index.min(), df.index.max())
weekday_holidays = int((~all_weekdays.isin(df.index)).sum())

n_dividends = int((raw["Dividends"] > 0).sum()) if "Dividends" in raw else None
n_splits = int((raw["Stock Splits"] > 0).sum()) if "Stock Splits" in raw else None

data_info = {
    "rows_in_file": n_rows_in_file,
    "duplicate_dates_removed": n_dupes,
    "missing_price_rows_dropped": n_missing,
    "trading_days_used": len(df),
    "first_date": str(df.index.min().date()),
    "last_date": str(df.index.max().date()),
    "weekday_exchange_holidays": weekday_holidays,
    "dividend_events": n_dividends,
    "split_events": n_splits,
}
if "Close" in raw:
    ratio = (raw["Adj Close"] / raw["Close"]).dropna()
    data_info["adj_close_over_close_first_day"] = round(float(ratio.head(1).item()), 4)
    data_info["adj_close_over_close_last_day"] = round(float(ratio.tail(1).item()), 4)
results["data"] = data_info
print("DATA", json.dumps(data_info, indent=2))

# ============================================================
# A1 Data visualisation
# ============================================================
daily_return = df["Price"].pct_change()
vol_20d = daily_return.rolling(20).std() * np.sqrt(252) * 100

yearly = df["Price"].groupby(df.index.year).agg(["first", "last", "min", "max"])
yearly["return_pct"] = ((yearly["last"] / yearly["first"]) * 100 - 100).round(1)
yearly["ann_vol_pct"] = (daily_return.groupby(daily_return.index.year).std() * np.sqrt(252) * 100).round(1)
yearly.to_csv(OUT_DIR / "a1_yearly_summary.csv")

peak_date = df["Price"].idxmax()
trough_date = df["Price"].idxmin()
running_max = df["Price"].cummax()
drawdown = df["Price"] / running_max * 100 - 100
max_dd_date = drawdown.idxmin()
max_dd_peak_date = df.loc[:max_dd_date, "Price"].idxmax()

a1 = {
    "start_price": float(df["Price"].head(1).item()),
    "end_price": float(df["Price"].tail(1).item()),
    "total_return_pct": float(df["Price"].tail(1).item() / df["Price"].head(1).item() * 100 - 100),
    "peak_price": float(df["Price"].max()),
    "peak_date": str(peak_date.date()),
    "trough_price": float(df["Price"].min()),
    "trough_date": str(trough_date.date()),
    "max_drawdown_pct": float(drawdown.min()),
    "max_drawdown_from": str(max_dd_peak_date.date()),
    "max_drawdown_to": str(max_dd_date.date()),
    "largest_daily_rise_pct": float(daily_return.max() * 100),
    "largest_daily_rise_date": str(daily_return.idxmax().date()),
    "largest_daily_fall_pct": float(daily_return.min() * 100),
    "largest_daily_fall_date": str(daily_return.idxmin().date()),
    "overall_ann_vol_pct": float(daily_return.std() * np.sqrt(252) * 100),
    "yearly": yearly.reset_index().rename(columns={"Date": "year"}).to_dict(orient="records"),
}
results["A1"] = a1

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
ax1.plot(df.index, df["Price"], color="#1f4e79", linewidth=1.2, label="MSFT adjusted close")
ax1.scatter([peak_date], [a1["peak_price"]], color="#2e7d32", zorder=3,
            label=f"Peak {a1['peak_price']:.2f} ({a1['peak_date']})")
ax1.scatter([trough_date], [a1["trough_price"]], color="#c62828", zorder=3,
            label=f"Low {a1['trough_price']:.2f} ({a1['trough_date']})")
ax1.axvspan(max_dd_peak_date, max_dd_date, color="#c62828", alpha=0.08,
            label=f"Largest drawdown {a1['max_drawdown_pct']:.1f}%")
ax1.set_title("Microsoft (MSFT) daily adjusted closing price, 2021 to 2025")
ax1.set_ylabel("Adjusted close (USD)")
ax1.grid(alpha=0.3)
ax1.legend(loc="upper left", fontsize=9)
ax2.plot(vol_20d.index, vol_20d, color="#6a1b9a", linewidth=1)
ax2.set_ylabel("20 day volatility\n(annualised %)")
ax2.set_xlabel("Date")
ax2.grid(alpha=0.3)
ax2.xaxis.set_major_locator(mdates.YearLocator())
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
save(fig, "a1_price_series.png")

# ============================================================
# A2 Explanatory variables
# ============================================================
def ema_sma_seeded(series, span):
    """EMA with alpha = 2 / (span + 1), seeded with the simple average of the
    first `span` values. Earlier rows are left empty rather than guessed."""
    alpha = 2 / (span + 1)
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) < span:
        return pd.Series(out, index=series.index)
    out[span - 1] = values[:span].mean()   # seed with the simple average
    for i in range(span, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=series.index)


def rsi_wilder(series, period=14):
    """Relative Strength Index using Wilder's smoothing (alpha = 1 / period).
    The first average gain and loss are simple averages of the first `period`
    price changes, so the first RSI value appears on row `period`."""
    change = series.diff().to_numpy(dtype=float)
    gain = np.where(change > 0, change, 0.0)
    loss = np.where(change < 0, np.abs(change), 0.0)
    out = np.full(len(series), np.nan)
    if len(series) <= period:
        return pd.Series(out, index=series.index)
    avg_gain, avg_loss = gain[1:period + 1].mean(), loss[1:period + 1].mean()
    # 100 * G / (G + L) equals 100 minus 100 / (1 + G / L), without dividing by zero
    out[period] = 100 * avg_gain / (avg_gain + avg_loss)
    for i in range(period + 1, len(series)):
        avg_gain = (avg_gain * (period - 1) + gain[i]) / period
        avg_loss = (avg_loss * (period - 1) + loss[i]) / period
        out[i] = 100 * avg_gain / (avg_gain + avg_loss)
    return pd.Series(out, index=series.index)


df["MA20"] = df["Price"].rolling(window=20, min_periods=20).mean()
df["EMA20"] = ema_sma_seeded(df["Price"], 20)
df["MA50"] = df["Price"].rolling(window=50, min_periods=50).mean()
df["RSI14"] = rsi_wilder(df["Price"], 14)

# Validation checks against independent calculations
check_ma20 = float(np.abs(df["MA20"].tail(1).item() - df["Price"].tail(20).mean()))
pandas_ema = df["Price"].ewm(span=20, adjust=False).mean()
ema_gap_late = float((df["EMA20"] / pandas_ema).tail(250).sub(1).abs().max())
rsi_in_range = bool(df["RSI14"].dropna().between(0, 100).all())
results["A2_validation"] = {
    "ma20_last_row_abs_diff_vs_manual_mean": check_ma20,
    "ema20_max_relative_gap_vs_pandas_last_250_rows": ema_gap_late,
    "rsi_all_between_0_and_100": rsi_in_range,
}

# Target: the next trading day's adjusted close, plus its date
df["Target"] = df["Price"].shift(-1)
df["TargetDate"] = pd.Series(df.index, index=df.index).shift(-1)

rows_before = len(df)
first_complete = df["MA50"].first_valid_index()
model_df = df.dropna(subset=["MA20", "EMA20", "MA50", "RSI14", "Target"]).copy()
results["A2_rows"] = {
    "rows_before_dropping": rows_before,
    "rows_dropped_warmup": int((df.index < first_complete).sum()),
    "rows_dropped_no_target": 1,
    "rows_in_model_dataset": len(model_df),
    "first_model_date": str(model_df.index.min().date()),
    "last_model_date": str(model_df.index.max().date()),
}

sample_cols = ["Price", "MA20", "EMA20", "MA50", "RSI14", "Target"]
sample = pd.concat([model_df[sample_cols].head(5), model_df[sample_cols].tail(5)]).round(2)
sample.to_csv(OUT_DIR / "a2_sample_dataset.csv")
model_df[sample_cols + ["TargetDate"]].to_csv(OUT_DIR / "model_dataset.csv")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
ax1.plot(df.index, df["Price"], color="#9e9e9e", linewidth=1, label="Adjusted close")
ax1.plot(df.index, df["MA20"], color="#1f77b4", linewidth=1.1, label="MA20")
ax1.plot(df.index, df["EMA20"], color="#ff7f0e", linewidth=1.1, label="EMA20")
ax1.plot(df.index, df["MA50"], color="#2ca02c", linewidth=1.3, label="MA50")
ax1.set_title("MSFT price with moving averages and 14 day RSI")
ax1.set_ylabel("USD")
ax1.grid(alpha=0.3)
ax1.legend(loc="upper left")
ax2.plot(df.index, df["RSI14"], color="#6a1b9a", linewidth=0.9)
ax2.axhline(70, color="#c62828", linestyle="--", linewidth=0.8)
ax2.axhline(30, color="#2e7d32", linestyle="--", linewidth=0.8)
ax2.set_ylim(0, 100)
ax2.set_ylabel("RSI14")
ax2.set_xlabel("Date")
ax2.grid(alpha=0.3)
save(fig, "a2_indicators.png")

# ============================================================
# A3 Chronological train and test split
# ============================================================
train = model_df[model_df["TargetDate"] <= TRAIN_TARGET_END]
test = model_df[model_df["TargetDate"] > TRAIN_TARGET_END]
assert train.index.max() < test.index.min()
assert train["TargetDate"].max() <= test.index.min()

results["A3"] = {
    "split_rule": "train if target date on or before 31 Dec 2024, test if target date in 2025",
    "train_rows": len(train),
    "test_rows": len(test),
    "train_share_pct": round(len(train) / len(model_df) * 100, 1),
    "train_feature_dates": [str(train.index.min().date()), str(train.index.max().date())],
    "train_target_dates": [str(train["TargetDate"].min().date()), str(train["TargetDate"].max().date())],
    "test_feature_dates": [str(test.index.min().date()), str(test.index.max().date())],
    "test_target_dates": [str(test["TargetDate"].min().date()), str(test["TargetDate"].max().date())],
    "seed": SEED,
    "train_price_max": float(train["Target"].max()),
    "test_price_max": float(test["Target"].max()),
    "test_days_above_train_max": int((test["Target"] > train["Target"].max()).sum()),
}

y_train, y_test = train["Target"], test["Target"]

# ============================================================
# A4 Linear regression on MA20 and MA50
# ============================================================
lr = LinearRegression()
lr.fit(train[LR_FEATURES], y_train)

# ============================================================
# A5 Prediction and evaluation
# ============================================================
pred_lr = pd.Series(lr.predict(test[LR_FEATURES]), index=test.index)
pred_naive = test["Price"]                 # tomorrow equals today
train_pred_lr = lr.predict(train[LR_FEATURES])

results["A5"] = {
    "linear_regression_test": metrics(y_test, pred_lr),
    "naive_baseline_test": metrics(y_test, pred_naive),
    "linear_regression_train": metrics(y_train, train_pred_lr),
    "lr_direction_accuracy": direction_accuracy(test["Price"], y_test, pred_lr),
    "lr_mean_error_pred_minus_actual": float(np.mean(np.subtract(pred_lr, y_test))),
    "test_mean_price": float(y_test.mean()),
}

# ============================================================
# A6 Regression equation
# ============================================================
results["A6"] = {
    "intercept_alpha": float(lr.intercept_),
    "beta_MA20": float(lr.coef_[0]),
    "beta_MA50": float(lr.coef_[1]),
    "beta_sum": float(lr.coef_.sum()),
    "corr_MA20_MA50_train": float(train["MA20"].corr(train["MA50"])),
}

# Coefficient stability: refit on each half of the training period
half = len(train) // 2
for name, part in [("first_half", train.iloc[:half]), ("second_half", train.iloc[half:])]:
    m = LinearRegression().fit(part[LR_FEATURES], part["Target"])
    results["A6"][name] = {
        "dates": [str(part.index.min().date()), str(part.index.max().date())],
        "intercept_alpha": float(m.intercept_),
        "beta_MA20": float(m.coef_[0]),
        "beta_MA50": float(m.coef_[1]),
    }

# ============================================================
# A7 Random forest with tuning on training data only
# ============================================================
param_grid = {
    "n_estimators": [200, 500],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 5, 10],
    "max_features": [1.0, "sqrt"],
}
tscv = TimeSeriesSplit(n_splits=5)
search = GridSearchCV(
    RandomForestRegressor(random_state=SEED, n_jobs=-1),
    param_grid,
    cv=tscv,
    scoring="neg_mean_absolute_error",
    n_jobs=1,
)
search.fit(train[RF_FEATURES], y_train)
rf = search.best_estimator_

cv_table = pd.DataFrame(search.cv_results_)[
    ["params", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score")
cv_table["cv_MAE"] = cv_table["mean_test_score"].abs()
cv_table[["params", "cv_MAE", "std_test_score", "rank_test_score"]].to_csv(
    OUT_DIR / "a7_rf_cv_results.csv", index=False)

pred_rf = pd.Series(rf.predict(test[RF_FEATURES]), index=test.index)
train_pred_rf = rf.predict(train[RF_FEATURES])

# Default forest (no tuning) for reference
rf_default = RandomForestRegressor(random_state=SEED, n_jobs=-1).fit(train[RF_FEATURES], y_train)
pred_rf_default = rf_default.predict(test[RF_FEATURES])

# Linear regression on the same four features, to separate the effect of
# the feature set from the effect of the model type
lr4 = LinearRegression().fit(train[RF_FEATURES], y_train)
pred_lr4 = lr4.predict(test[RF_FEATURES])

train_max = float(y_train.max())
results["A7"] = {
    "best_params": search.best_params_,
    "best_cv_MAE": float(abs(search.best_score_)),
    "cv_folds": 5,
    "grid_size": int(len(cv_table)),
    "random_forest_test": metrics(y_test, pred_rf),
    "random_forest_train": metrics(y_train, train_pred_rf),
    "random_forest_default_test": metrics(y_test, pred_rf_default),
    "lr_four_features_test": metrics(y_test, pred_lr4),
    "rf_direction_accuracy": direction_accuracy(test["Price"], y_test, pred_rf),
    "rf_max_prediction": float(pred_rf.max()),
    "train_target_max": train_max,
    "feature_importance": dict(zip(RF_FEATURES, map(float, rf.feature_importances_))),
}

# Error by quarter, plus errors on days when the price was above the
# highest training price (where tree models cannot extrapolate)
abs_err = pd.DataFrame({
    "naive": np.abs(np.subtract(pred_naive, y_test)),
    "linear_regression": np.abs(np.subtract(pred_lr, y_test)),
    "random_forest": np.abs(np.subtract(pred_rf, y_test)),
}, index=test.index)
target_quarter = pd.DatetimeIndex(test["TargetDate"]).to_period("Q")
quarterly_mae = abs_err.groupby(target_quarter).mean().round(2)
quarterly_mae.index = quarterly_mae.index.astype(str)
quarterly_mae.to_csv(OUT_DIR / "a7_quarterly_mae.csv")
above = y_test > train_max
results["A7"]["mae_when_price_above_train_max"] = abs_err[above].mean().round(2).to_dict()
results["A7"]["mae_when_price_within_train_range"] = abs_err[~above].mean().round(2).to_dict()
results["A7"]["quarterly_mae"] = quarterly_mae.to_dict(orient="index")

comparison = pd.DataFrame({
    "Naive baseline": results["A5"]["naive_baseline_test"],
    "Linear regression (MA20, MA50)": results["A5"]["linear_regression_test"],
    "Random forest (tuned, 4 features)": results["A7"]["random_forest_test"],
    "Random forest (default, 4 features)": results["A7"]["random_forest_default_test"],
    "Linear regression (4 features)": results["A7"]["lr_four_features_test"],
}).T.round(4)
comparison.to_csv(OUT_DIR / "model_comparison.csv")
print(comparison)

pd.DataFrame({
    "actual": y_test, "naive": pred_naive, "linear_regression": pred_lr,
    "random_forest": pred_rf,
}).to_csv(OUT_DIR / "test_predictions.csv")

# Figures for A5 and A7
target_dates = pd.DatetimeIndex(test["TargetDate"])


def pred_chart(pred, label, colour, fname, title, extra_line=None):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(target_dates, y_test.to_numpy(), color="black", linewidth=1.3, label="Actual price")
    ax.plot(target_dates, pred.to_numpy(), color=colour, linewidth=1.2, label=label)
    if extra_line is not None:
        ax.axhline(extra_line, color="#c62828", linestyle="--", linewidth=0.9,
                   label=f"Highest training target ({extra_line:.2f})")
    ax.set_title(title)
    ax.set_xlabel("Target date (the trading day being predicted)")
    ax.set_ylabel("Adjusted close (USD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    save(fig, fname)


pred_chart(pred_lr, "Linear regression prediction", "#1f77b4", "a5_lr_vs_actual.png",
           "Linear regression (MA20, MA50): predicted vs actual, test period 2025")
pred_chart(pred_rf, "Random forest prediction", "#2ca02c", "a7_rf_vs_actual.png",
           "Random forest (MA20, EMA20, MA50, RSI14): predicted vs actual, test period 2025",
           extra_line=train_max)

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(target_dates, y_test.to_numpy(), color="black", linewidth=1.4, label="Actual")
ax.plot(target_dates, pred_naive.to_numpy(), color="#9e9e9e", linewidth=1, label="Naive (previous day's price)")
ax.plot(target_dates, pred_lr.to_numpy(), color="#1f77b4", linewidth=1.1, label="Linear regression")
ax.plot(target_dates, pred_rf.to_numpy(), color="#2ca02c", linewidth=1.1, label="Random forest")
ax.axhline(train_max, color="#c62828", linestyle="--", linewidth=0.9, label="Highest training target")
ax.set_title("All models on the same 2025 test period")
ax.set_xlabel("Target date")
ax.set_ylabel("Adjusted close (USD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.grid(alpha=0.3)
ax.legend(loc="upper left")
save(fig, "a7_all_models.png")

# ============================================================
# Reproducibility record
# ============================================================
results["environment"] = {
    "python": platform.python_version(),
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "scikit_learn": sklearn.__version__,
    "matplotlib": matplotlib.__version__,
    "seed": SEED,
}
with open(OUT_DIR / "results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps({k: results[k] for k in ["A3", "A5", "A6", "A7"]}, indent=2, default=str))

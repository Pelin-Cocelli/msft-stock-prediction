"""
Download five complete calendar years (2021 to 2025) of daily MSFT prices
from Yahoo Finance and save them to data/msft_daily.csv.

Run once:  python get_data.py
"""
from datetime import date, datetime
from pathlib import Path

import yfinance as yf

TICKER = "MSFT"
START = datetime(2021, 1, 1)
END = datetime(2026, 1, 1)  # yfinance treats the end date as exclusive

out_dir = Path(__file__).parent / "data"
out_dir.mkdir(exist_ok=True)

# auto_adjust=False keeps both the raw Close and the Adj Close columns,
# plus Dividends and Stock Splits so corporate actions can be documented.
history = yf.Ticker(TICKER).history(start=START, end=END, auto_adjust=False)
history.index = history.index.tz_localize(None).normalize()
history.index.name = "Date"

history.to_csv(out_dir / "msft_daily.csv")

with open(out_dir / "extraction_info.txt", "w") as f:
    f.write(f"Source: Yahoo Finance via yfinance {yf.__version__}\n")
    f.write(f"Ticker: {TICKER}\n")
    f.write(f"Extraction date: {date.today().isoformat()}\n")
    f.write(f"Rows: {len(history)}\n")
    f.write(f"First date: {history.index.min().date()}\n")
    f.write(f"Last date: {history.index.max().date()}\n")

print(f"Saved {len(history)} rows to {out_dir / 'msft_daily.csv'}")

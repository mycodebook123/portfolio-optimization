"""
data_loader.py
Fetches historical price data for TSLA, BND, SPY from YFinance,
cleans it, and saves processed CSVs to data/processed/.
"""

import pandas as pd
import yfinance as yf
import os

TICKERS = ["TSLA", "BND", "SPY"]
START_DATE = "2015-01-01"
END_DATE = "2026-06-30"
OUTPUT_DIR = os.path.join("data", "processed")


def fetch_ticker_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch and flatten data for a single ticker."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index.name = "Date"
    df = df.reset_index()
    df["Ticker"] = ticker
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: type checks, missing value handling."""
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    numeric_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[numeric_cols] = df[numeric_cols].ffill().bfill()

    missing_before = df[numeric_cols].isna().sum().sum()
    if missing_before > 0:
        print(f"Warning: {missing_before} missing values remained after fill.")

    return df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_data = {}

    for ticker in TICKERS:
        print(f"Fetching {ticker}...")
        raw = fetch_ticker_data(ticker, START_DATE, END_DATE)
        cleaned = clean_data(raw)
        all_data[ticker] = cleaned

        out_path = os.path.join(OUTPUT_DIR, f"{ticker}.csv")
        cleaned.to_csv(out_path, index=False)
        print(f"  -> saved {len(cleaned)} rows to {out_path}")

    combined = pd.concat(all_data.values(), ignore_index=True)
    combined_path = os.path.join(OUTPUT_DIR, "combined.csv")
    combined.to_csv(combined_path, index=False)
    print(f"Saved combined dataset ({len(combined)} rows) to {combined_path}")


if __name__ == "__main__":
    main()

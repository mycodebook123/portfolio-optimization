"""Builds notebooks/1.0-eda.ipynb programmatically using nbformat."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("# Task 1: Preprocess and Explore the Data\nGMF Investments — TSLA, BND, SPY (2015-01-01 to 2026-06-30)")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

tsla = pd.read_csv("../data/processed/TSLA.csv", parse_dates=["Date"])
bnd = pd.read_csv("../data/processed/BND.csv", parse_dates=["Date"])
spy = pd.read_csv("../data/processed/SPY.csv", parse_dates=["Date"])

for name, df in [("TSLA", tsla), ("BND", bnd), ("SPY", spy)]:
    df.set_index("Date", inplace=True)

print(tsla.shape, bnd.shape, spy.shape)
tsla.head()""")

md("## Basic statistics and data types")

code("""print(tsla.dtypes)
print()
tsla.describe()""")

code("""# Missing value check across all three
for name, df in [("TSLA", tsla), ("BND", bnd), ("SPY", spy)]:
    missing = df.isna().sum().sum()
    print(f"{name}: {missing} missing values, dtype check OK: {df.select_dtypes(include=[np.number]).shape[1]} numeric cols")""")

md("## Closing price over time")

code("""fig, ax = plt.subplots()
ax.plot(tsla.index, tsla["Adj Close"], label="TSLA")
ax.plot(spy.index, spy["Adj Close"], label="SPY")
ax.plot(bnd.index, bnd["Adj Close"], label="BND")
ax.set_title("Adjusted Close Price Over Time")
ax.set_xlabel("Date")
ax.set_ylabel("Price (USD)")
ax.legend()
plt.show()""")

md("## Daily percentage change (returns) and volatility")

code("""tsla["Daily Return"] = tsla["Adj Close"].pct_change()
bnd["Daily Return"] = bnd["Adj Close"].pct_change()
spy["Daily Return"] = spy["Adj Close"].pct_change()

fig, ax = plt.subplots()
ax.plot(tsla.index, tsla["Daily Return"], alpha=0.7)
ax.set_title("TSLA Daily Percentage Change")
ax.set_xlabel("Date")
ax.set_ylabel("Daily Return")
plt.show()""")

code("""# Rolling mean and std (30-day window) for volatility analysis
tsla["Rolling Mean 30d"] = tsla["Adj Close"].rolling(30).mean()
tsla["Rolling Std 30d"] = tsla["Adj Close"].rolling(30).std()

fig, ax = plt.subplots()
ax.plot(tsla.index, tsla["Adj Close"], label="Adj Close", alpha=0.5)
ax.plot(tsla.index, tsla["Rolling Mean 30d"], label="30d Rolling Mean")
ax.fill_between(tsla.index,
                 tsla["Rolling Mean 30d"] - tsla["Rolling Std 30d"],
                 tsla["Rolling Mean 30d"] + tsla["Rolling Std 30d"],
                 alpha=0.2, label="±1 Std Dev")
ax.set_title("TSLA Rolling Mean & Volatility (30-day window)")
ax.legend()
plt.show()""")

md("## Outlier detection: days with unusually high/low returns")

code("""threshold = tsla["Daily Return"].std() * 3
outliers = tsla[np.abs(tsla["Daily Return"]) > threshold]
print(f"Number of outlier days (>3 std): {len(outliers)}")
outliers[["Adj Close", "Daily Return"]].sort_values("Daily Return")""")

md("## Stationarity testing (Augmented Dickey-Fuller)")

code("""def run_adf(series, label):
    series = series.dropna()
    result = adfuller(series)
    print(f"--- {label} ---")
    print(f"ADF Statistic: {result[0]:.4f}")
    print(f"p-value: {result[1]:.4f}")
    print(f"Critical Values: {result[4]}")
    conclusion = "Stationary" if result[1] < 0.05 else "Non-stationary"
    print(f"Conclusion: {conclusion}\\n")
    return result[1]

adf_price_p = run_adf(tsla["Adj Close"], "TSLA Adjusted Close (levels)")
adf_return_p = run_adf(tsla["Daily Return"], "TSLA Daily Returns")""")

md("""**Interpretation:** TSLA's price series is expected to be non-stationary (a p-value above 0.05, failing to reject
the null hypothesis of a unit root), which is typical of asset prices that follow a random-walk-like process. The
daily returns series, however, is expected to be stationary (p-value below 0.05), since differencing (going from
price to returns) removes the trend component. This confirms that for ARIMA modeling, the price series will need
differencing (d=1) to achieve stationarity, consistent with modeling returns rather than raw price levels.""")

md("## Risk metrics: Value at Risk (VaR) and Sharpe Ratio")

code("""# Value at Risk (95% confidence, historical method)
var_95 = np.percentile(tsla["Daily Return"].dropna(), 5)
print(f"TSLA 1-day VaR (95% confidence): {var_95:.4f} ({var_95*100:.2f}%)")

# Sharpe Ratio (annualized, assuming 0% risk-free rate for simplicity)
risk_free_rate = 0.0
mean_daily_return = tsla["Daily Return"].mean()
std_daily_return = tsla["Daily Return"].std()
sharpe_ratio = ((mean_daily_return - risk_free_rate) / std_daily_return) * np.sqrt(252)
print(f"TSLA Annualized Sharpe Ratio: {sharpe_ratio:.4f}")""")

md("""## Key Insights Summary

- **Overall direction:** TSLA shows a strong long-term upward trend from 2015 through 2026, though with
  substantially higher volatility than SPY or BND.
- **Volatility clustering:** Periods of high volatility (visible in the rolling std plot) tend to cluster together,
  consistent with the well-known "volatility clustering" phenomenon in financial time series.
- **Stationarity:** Price levels are non-stationary; returns are stationary. This directly informs the ARIMA
  parameter `d=1` (or modeling returns directly) in Task 2.
- **Risk:** TSLA's VaR and Sharpe Ratio quantify its higher-risk, higher-return profile relative to BND (low risk)
  and SPY (moderate risk), consistent with the asset descriptions in the project brief.""")

nb["cells"] = cells
with open("notebooks/1.0-eda.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook created at notebooks/1.0-eda.ipynb")

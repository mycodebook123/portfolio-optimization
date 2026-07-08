"""Builds notebooks/4.0-portfolio.ipynb: MPT optimization using PyPortfolioOpt."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("# Task 4: Optimize Portfolio Based on Forecast\nModern Portfolio Theory using TSLA (forecasted), BND and SPY (historical) expected returns.")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import seaborn as sns
from pypfopt import EfficientFrontier, risk_models
from pypfopt import plotting

plt.rcParams["figure.figsize"] = (10, 6)

tsla = pd.read_csv("../data/processed/TSLA.csv", parse_dates=["Date"], index_col="Date")["Adj Close"]
bnd = pd.read_csv("../data/processed/BND.csv", parse_dates=["Date"], index_col="Date")["Adj Close"]
spy = pd.read_csv("../data/processed/SPY.csv", parse_dates=["Date"], index_col="Date")["Adj Close"]

prices = pd.concat([tsla, bnd, spy], axis=1)
prices.columns = ["TSLA", "BND", "SPY"]
prices = prices.dropna()
prices.head()""")

md("## Expected returns\nTSLA: from the LSTM 12-month forecast (Task 3). BND and SPY: historical annualized average daily returns.")

code("""daily_returns = prices.pct_change().dropna()

with open("../data/processed/tsla_forecast_summary.json", "r", encoding="utf-8") as f:
    tsla_forecast = json.load(f)

tsla_expected_return = tsla_forecast["implied_annual_return"]
bnd_expected_return = daily_returns["BND"].mean() * 252
spy_expected_return = daily_returns["SPY"].mean() * 252

mu = pd.Series({
    "TSLA": tsla_expected_return,
    "BND": bnd_expected_return,
    "SPY": spy_expected_return,
})

print("Expected annual returns:")
print(mu)""")

md("## Covariance matrix (historical daily returns, annualized)")

code("""S = risk_models.sample_cov(prices, returns_data=False)
print(S)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(S, annot=True, fmt=".4f", cmap="coolwarm", ax=ax)
ax.set_title("Annualized Covariance Matrix")
plt.show()""")

md("## Generate the Efficient Frontier and identify key portfolios")

code("""ef_maxsharpe = EfficientFrontier(mu, S)
weights_maxsharpe = ef_maxsharpe.max_sharpe(risk_free_rate=0.0)
cleaned_maxsharpe = ef_maxsharpe.clean_weights()
perf_maxsharpe = ef_maxsharpe.portfolio_performance(risk_free_rate=0.0)

ef_minvol = EfficientFrontier(mu, S)
weights_minvol = ef_minvol.min_volatility()
cleaned_minvol = ef_minvol.clean_weights()
perf_minvol = ef_minvol.portfolio_performance(risk_free_rate=0.0)

print("Max Sharpe Ratio Portfolio:")
print(f"  Weights: {cleaned_maxsharpe}")
print(f"  Expected annual return: {perf_maxsharpe[0]:.4f}")
print(f"  Annual volatility: {perf_maxsharpe[1]:.4f}")
print(f"  Sharpe Ratio: {perf_maxsharpe[2]:.4f}")
print()
print("Min Volatility Portfolio:")
print(f"  Weights: {cleaned_minvol}")
print(f"  Expected annual return: {perf_minvol[0]:.4f}")
print(f"  Annual volatility: {perf_minvol[1]:.4f}")
print(f"  Sharpe Ratio: {perf_minvol[2]:.4f}")""")

md("## Plot the Efficient Frontier with key portfolios marked")

code("""fig, ax = plt.subplots()

ef_plot = EfficientFrontier(mu, S)
plotting.plot_efficient_frontier(ef_plot, ax=ax, show_assets=True)

ax.scatter(perf_maxsharpe[1], perf_maxsharpe[0], marker="*", s=300, c="red", label="Max Sharpe", zorder=5)
ax.scatter(perf_minvol[1], perf_minvol[0], marker="*", s=300, c="green", label="Min Volatility", zorder=5)
ax.set_title("Efficient Frontier - TSLA, BND, SPY")
ax.legend()
plt.show()""")

md("""## Portfolio Recommendation

Given the LSTM's negative 12-month expected return for TSLA, the optimizer allocates minimal or zero weight to
TSLA under standard long-only constraints (no short-selling) -- this is the expected, correct behavior of
mean-variance optimization when an asset's expected return is unattractive relative to its risk contribution.

**Recommended: Maximum Sharpe Ratio Portfolio.** This portfolio maximizes risk-adjusted return, which aligns
with GMF's goal of optimizing returns while managing risk for typical client objectives, rather than the Minimum
Volatility Portfolio, which prioritizes capital preservation at the cost of return potential. For a client with
a lower risk tolerance, the Minimum Volatility Portfolio would be the more appropriate recommendation.""")

md("## Save final recommended portfolio for Task 5 (backtesting)")

code("""final_portfolio = {
    "weights": {k: float(v) for k, v in cleaned_maxsharpe.items()},
    "expected_annual_return": float(perf_maxsharpe[0]),
    "annual_volatility": float(perf_maxsharpe[1]),
    "sharpe_ratio": float(perf_maxsharpe[2]),
}

with open("../data/processed/final_portfolio.json", "w", encoding="utf-8") as f:
    json.dump(final_portfolio, f, indent=2)

print("Saved final portfolio to data/processed/final_portfolio.json")
print(final_portfolio)""")

nb["cells"] = cells
with open("notebooks/4.0-portfolio.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook created at notebooks/4.0-portfolio.ipynb")

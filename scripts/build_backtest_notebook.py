"""Builds notebooks/5.0-backtest.ipynb: strategy vs benchmark backtesting."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("# Task 5: Strategy Backtesting\nCompare the recommended MPT portfolio against a 60% SPY / 40% BND benchmark over the last year of data, with monthly rebalancing.")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

plt.rcParams["figure.figsize"] = (12, 6)

tsla = pd.read_csv("../data/processed/TSLA.csv", parse_dates=["Date"], index_col="Date")["Adj Close"]
bnd = pd.read_csv("../data/processed/BND.csv", parse_dates=["Date"], index_col="Date")["Adj Close"]
spy = pd.read_csv("../data/processed/SPY.csv", parse_dates=["Date"], index_col="Date")["Adj Close"]

prices = pd.concat([tsla, bnd, spy], axis=1)
prices.columns = ["TSLA", "BND", "SPY"]
prices = prices.dropna()

with open("../data/processed/final_portfolio.json", "r", encoding="utf-8") as f:
    final_portfolio = json.load(f)

strategy_weights = final_portfolio["weights"]
benchmark_weights = {"TSLA": 0.0, "BND": 0.40, "SPY": 0.60}

print("Strategy weights:", strategy_weights)
print("Benchmark weights:", benchmark_weights)""")

md("## Define backtesting window: last year of data (2025-07-01 to 2026-06-30), out of training sample")

code("""backtest = prices.loc["2025-07-01":"2026-06-30"]
print(f"Backtest period: {backtest.index.min().date()} to {backtest.index.max().date()} ({len(backtest)} trading days)")
backtest_returns = backtest.pct_change().dropna()""")

md("## Simulate with monthly rebalancing")

code("""def simulate_portfolio(returns, weights, rebalance="M"):
    tickers = list(weights.keys())
    w = np.array([weights[t] for t in tickers])

    portfolio_returns = []
    period_groups = returns.groupby(pd.Grouper(freq=rebalance))

    for _, period_returns in period_groups:
        if len(period_returns) == 0:
            continue
        # Within each rebalance period, weights drift with returns, then reset at period start
        current_weights = w.copy()
        for _, day_returns in period_returns.iterrows():
            day_ret = np.dot(current_weights, day_returns[tickers].values)
            portfolio_returns.append(day_ret)
            # drift weights forward based on relative asset performance that day
            current_weights = current_weights * (1 + day_returns[tickers].values)
            if current_weights.sum() > 0:
                current_weights = current_weights / current_weights.sum() * w.sum()

    return pd.Series(portfolio_returns, index=returns.index[:len(portfolio_returns)])

strategy_returns = simulate_portfolio(backtest_returns, strategy_weights, rebalance="ME")
benchmark_returns = simulate_portfolio(backtest_returns, benchmark_weights, rebalance="ME")

strategy_cumulative = (1 + strategy_returns).cumprod()
benchmark_cumulative = (1 + benchmark_returns).cumprod()

print(f"Strategy final cumulative return: {strategy_cumulative.iloc[-1] - 1:.4f}")
print(f"Benchmark final cumulative return: {benchmark_cumulative.iloc[-1] - 1:.4f}")""")

md("## Plot cumulative returns: strategy vs benchmark")

code("""fig, ax = plt.subplots()
ax.plot(strategy_cumulative.index, strategy_cumulative, label="Strategy (54.7% BND / 45.3% SPY)")
ax.plot(benchmark_cumulative.index, benchmark_cumulative, label="Benchmark (60% SPY / 40% BND)")
ax.set_title("Cumulative Returns: Strategy vs Benchmark")
ax.set_xlabel("Date")
ax.set_ylabel("Growth of $1")
ax.legend()
ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
plt.show()""")

md("## Performance metrics: total return, annualized return, Sharpe ratio, max drawdown")

code("""def compute_metrics(returns, cumulative):
    total_return = cumulative.iloc[-1] - 1
    n_days = len(returns)
    annualized_return = (1 + total_return) ** (252 / n_days) - 1
    annualized_vol = returns.std() * np.sqrt(252)
    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else np.nan

    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
    }

strategy_metrics = compute_metrics(strategy_returns, strategy_cumulative)
benchmark_metrics = compute_metrics(benchmark_returns, benchmark_cumulative)

comparison = pd.DataFrame([strategy_metrics, benchmark_metrics], index=["Strategy", "Benchmark"])
print(comparison.to_string())""")

md("""## Conclusion and Reflection

Compare the total return, annualized return, Sharpe ratio, and max drawdown above. If the strategy outperforms
the benchmark on a risk-adjusted basis (Sharpe ratio), this provides preliminary support for the model-driven
approach; if not, it suggests the benchmark's simpler fixed allocation was competitive or superior over this
specific backtest window.

**Limitations of this backtest:**
- A single one-year window is a small sample; results may not generalize to other market regimes.
- The strategy's weights were derived from a forecast (LSTM) trained on data through mid-2026, and the backtest
  window overlaps with data the forecast implicitly "knew about" via the trend it extrapolated -- a fully
  rigorous walk-forward backtest would retrain the model at each rebalancing point using only data available
  up to that point.
- Transaction costs, taxes, and slippage are not modeled; monthly rebalancing in practice would incur costs
  that reduce net returns for both strategies.
- The benchmark itself (60/40 SPY/BND) is a reasonable but arbitrary choice; other passive benchmarks (e.g.,
  100% SPY, or a target-date fund glide path) might tell a different story.""")

md("## Save backtest results")

code("""backtest_results = {
    "strategy": strategy_metrics,
    "benchmark": benchmark_metrics,
}
with open("../data/processed/backtest_results.json", "w", encoding="utf-8") as f:
    json.dump(backtest_results, f, indent=2, default=float)

print("Saved backtest results to data/processed/backtest_results.json")""")

nb["cells"] = cells
with open("notebooks/5.0-backtest.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook created at notebooks/5.0-backtest.ipynb")

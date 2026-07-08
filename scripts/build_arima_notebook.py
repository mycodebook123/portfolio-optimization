"""Builds notebooks/2.0-arima.ipynb programmatically using nbformat."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("# Task 2a: ARIMA/SARIMA Forecasting Model - TSLA\nChronological train/test split, auto_arima parameter search, evaluation.")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error

plt.rcParams["figure.figsize"] = (12, 5)

tsla = pd.read_csv("../data/processed/TSLA.csv", parse_dates=["Date"], index_col="Date")
tsla = tsla[["Adj Close"]].rename(columns={"Adj Close": "Close"})
tsla.head()""")

md("## Chronological train/test split\nTrain: 2015-01-01 to 2024-12-31. Test: 2025-01-01 to 2026-06-30. No shuffling.")

code("""train = tsla.loc[:"2024-12-31"]
test = tsla.loc["2025-01-01":]

print(f"Train: {train.shape[0]} rows, {train.index.min()} to {train.index.max()}")
print(f"Test:  {test.shape[0]} rows, {test.index.min()} to {test.index.max()}")""")

md("## auto_arima parameter search")

code("""auto_model = auto_arima(
    train["Close"],
    start_p=0, start_q=0,
    max_p=5, max_q=5,
    d=None,
    seasonal=False,
    stepwise=True,
    suppress_warnings=True,
    trace=True,
    error_action="ignore",
)
print(auto_model.summary())""")

md("## Fit final ARIMA model and forecast test period")

code("""order = auto_model.order
print(f"Selected (p, d, q): {order}")

n_periods = len(test)
forecast, conf_int = auto_model.predict(n_periods=n_periods, return_conf_int=True)

forecast_series = pd.Series(np.asarray(forecast), index=test.index)
lower_series = pd.Series(np.asarray(conf_int[:, 0]), index=test.index)
upper_series = pd.Series(np.asarray(conf_int[:, 1]), index=test.index)""")

md("## Evaluate: MAE, RMSE, MAPE")

code("""# Diagnostic: check for NaNs before computing metrics
print(f"forecast_series length: {len(forecast_series)}, NaNs: {forecast_series.isna().sum()}")
print(f"test[Close] length: {len(test)}, NaNs: {test['Close'].isna().sum()}")

# Align on valid (non-NaN) entries in both series
valid_mask = forecast_series.notna() & test["Close"].notna()
print(f"Valid (non-NaN) overlapping points: {valid_mask.sum()} / {len(test)}")

y_true = test["Close"][valid_mask]
y_pred = forecast_series[valid_mask]""")

code("""mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

print(f"ARIMA{order} Test Performance:")
print(f"  MAE:  {mae:.4f}")
print(f"  RMSE: {rmse:.4f}")
print(f"  MAPE: {mape:.2f}%")""")

md("## Visualize forecast vs actual")

code("""fig, ax = plt.subplots()
ax.plot(train.index[-200:], train["Close"].iloc[-200:], label="Train (last 200d)")
ax.plot(test.index, test["Close"], label="Actual (test)")
ax.plot(test.index, forecast_series, label="ARIMA Forecast", linestyle="--")
ax.fill_between(test.index, lower_series, upper_series, alpha=0.2, label="95% CI")
ax.set_title(f"ARIMA{order} Forecast vs Actual - TSLA")
ax.set_xlabel("Date")
ax.set_ylabel("Price (USD)")
ax.legend()
plt.show()""")

md("## Save results for later tasks (Task 3 and Task 4)")

code("""results = {
    "model": "ARIMA",
    "order": list(order),
    "mae": float(mae),
    "rmse": float(rmse),
    "mape": float(mape),
}
with open("../data/processed/arima_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("Saved ARIMA results to data/processed/arima_results.json")
print(results)""")

nb["cells"] = cells
with open("notebooks/2.0-arima.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook created at notebooks/2.0-arima.ipynb")

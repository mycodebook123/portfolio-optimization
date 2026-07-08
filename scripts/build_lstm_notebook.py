"""Builds notebooks/2.1-lstm.ipynb programmatically using nbformat."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("# Task 2b: LSTM Forecasting Model - TSLA\n60-day lookback window, chronological split, sequence-to-one forecasting.")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow import keras
from tensorflow.keras import layers

plt.rcParams["figure.figsize"] = (12, 5)
np.random.seed(42)

tsla = pd.read_csv("../data/processed/TSLA.csv", parse_dates=["Date"], index_col="Date")
tsla = tsla[["Adj Close"]].rename(columns={"Adj Close": "Close"})
tsla.head()""")

md("## Chronological train/test split (same boundary as ARIMA)")

code("""train = tsla.loc[:"2024-12-31"]
test = tsla.loc["2025-01-01":]

print(f"Train: {train.shape[0]} rows")
print(f"Test:  {test.shape[0]} rows")""")

md("## Scale data (fit scaler on train only to avoid lookahead bias)")

code("""scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train[["Close"]])
test_scaled = scaler.transform(test[["Close"]])

print(f"Train scaled range: [{train_scaled.min():.3f}, {train_scaled.max():.3f}]")""")

md("## Build sequences (60-day lookback window)")

code("""WINDOW = 60

def make_sequences(data, window):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

# Include the tail of train data so the test sequences have lookback context
full_scaled = np.concatenate([train_scaled, test_scaled], axis=0)
test_start_idx = len(train_scaled)

X_train, y_train = make_sequences(train_scaled, WINDOW)
X_full, y_full = make_sequences(full_scaled, WINDOW)

# Test sequences are the ones whose target falls within the test period
X_test = X_full[test_start_idx - WINDOW:]
y_test = y_full[test_start_idx - WINDOW:]

X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")""")

md("## Build and train the LSTM model")

code("""model = keras.Sequential([
    layers.Input(shape=(WINDOW, 1)),
    layers.LSTM(50, return_sequences=True),
    layers.Dropout(0.2),
    layers.LSTM(50, return_sequences=False),
    layers.Dropout(0.2),
    layers.Dense(25),
    layers.Dense(1),
])

model.compile(optimizer="adam", loss="mean_squared_error")
model.summary()""")

code("""history = model.fit(
    X_train, y_train,
    epochs=25,
    batch_size=32,
    validation_split=0.1,
    verbose=1,
)""")

code("""fig, ax = plt.subplots()
ax.plot(history.history["loss"], label="Train Loss")
ax.plot(history.history["val_loss"], label="Val Loss")
ax.set_title("LSTM Training Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss (scaled)")
ax.legend()
plt.show()""")

md("## Forecast test period and inverse-transform to price scale")

code("""y_pred_scaled = model.predict(X_test)

y_pred = scaler.inverse_transform(y_pred_scaled).flatten()
y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

test_dates = test.index[:len(y_true)]

print(f"Predictions: {len(y_pred)}, Actuals: {len(y_true)}, Dates: {len(test_dates)}")""")

md("## Evaluate: MAE, RMSE, MAPE")

code("""mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

print("LSTM Test Performance:")
print(f"  MAE:  {mae:.4f}")
print(f"  RMSE: {rmse:.4f}")
print(f"  MAPE: {mape:.2f}%")""")

md("## Visualize forecast vs actual")

code("""fig, ax = plt.subplots()
ax.plot(test_dates, y_true, label="Actual")
ax.plot(test_dates, y_pred, label="LSTM Forecast", linestyle="--")
ax.set_title("LSTM Forecast vs Actual - TSLA")
ax.set_xlabel("Date")
ax.set_ylabel("Price (USD)")
ax.legend()
plt.show()""")

md("## Save the trained model for use in Task 3")

code("""model.save("../data/processed/lstm_tsla_model.keras")
print("Model saved to data/processed/lstm_tsla_model.keras")

import joblib
joblib.dump(scaler, "../data/processed/lstm_scaler.pkl")
print("Scaler saved to data/processed/lstm_scaler.pkl")""")

md("## Save results and model comparison table")

code("""lstm_results = {
    "model": "LSTM",
    "window": WINDOW,
    "epochs": 25,
    "mae": float(mae),
    "rmse": float(rmse),
    "mape": float(mape),
}
with open("../data/processed/lstm_results.json", "w", encoding="utf-8") as f:
    json.dump(lstm_results, f, indent=2)

with open("../data/processed/arima_results.json", "r", encoding="utf-8") as f:
    arima_results = json.load(f)

comparison = pd.DataFrame([arima_results, lstm_results])[["model", "mae", "rmse", "mape"]]
print(comparison.to_string(index=False))
comparison.to_csv("../data/processed/model_comparison.csv", index=False)""")

md("""## Model Selection Discussion

Compare the MAE/RMSE/MAPE above. If LSTM's MAPE is meaningfully lower than ARIMA's, it suggests the deep learning
model captured nonlinear patterns beyond a pure random walk. If the two are close, or ARIMA is competitive, that
supports the Efficient Market Hypothesis framing from the project brief: added model complexity does not
necessarily buy better predictive accuracy for raw price levels. The better-performing model (by MAPE) should be
carried forward as the "best-performing model" for Task 3's future forecasting and Task 4's expected-return input.""")

nb["cells"] = cells
with open("notebooks/2.1-lstm.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook created at notebooks/2.1-lstm.ipynb")

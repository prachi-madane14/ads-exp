# Experiment 07: Time Series Forecasting
# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

# Step 1: Load Dataset
# Uses available local dataset with monthly passenger counts
_df = pd.read_csv('exp7_airlinepassenger.csv')

print("\n--- Dataset Validation ---")
print("Dataset loaded successfully.")
print(f"Shape: {_df.shape}")
print("\nColumns:", _df.columns.tolist())
print("\nDataset Info:")
_df.info()
print("\nFirst 5 Rows:")
print(_df.head())
print("--------------------------\n")

# Standardize column names if needed
cols_lower = {c.lower(): c for c in _df.columns}
date_col = cols_lower.get('month', _df.columns[0])
value_col = cols_lower.get('passengers', _df.select_dtypes(include='number').columns[-1])

_df[date_col] = pd.to_datetime(_df[date_col])
series = _df[[date_col, value_col]].dropna().sort_values(date_col).set_index(date_col)[value_col].astype(float)

if len(series) < 24:
    raise ValueError('Not enough observations for train/test forecasting; need at least 24 rows.')

# Step 2: Train-test split
train_size = int(len(series) * 0.8)
train, test = series.iloc[:train_size], series.iloc[train_size:]

# Step 3: Fit ARIMA model
# (2,1,2) is a common baseline for this dataset
model = ARIMA(train, order=(2, 1, 2))
model_fit = model.fit()

# Step 4: Forecast
forecast = model_fit.forecast(steps=len(test))

# Step 5: Evaluation
rmse = np.sqrt(mean_squared_error(test, forecast))
print(f'Forecast RMSE: {rmse:.2f}')

# Step 6: Visualization
plt.figure(figsize=(10, 6))
plt.plot(train.index, train.values, label='Train')
plt.plot(test.index, test.values, label='Test (Actual)')
plt.plot(test.index, forecast.values, label='Forecast')
plt.title('Time Series Forecasting using ARIMA')
plt.xlabel('Month')
plt.ylabel('Passengers')
plt.legend()
plt.tight_layout()
plt.show()

print("\nTime Series Analysis Completed")

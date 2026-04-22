# Time Series Forecasting (COVID Data) - FINAL CODE

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -------------------------------
# 1. LOAD DATASET (FIX PATH ERROR)
# -------------------------------
file_path = "Exp-7_time_series_covid19.csv"   # make sure file is in SAME folder

df = pd.read_csv(file_path)

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# -------------------------------
# 2. SELECT DATE COLUMNS ONLY
# -------------------------------
# (all columns after metadata columns)
date_cols = df.columns[11:]

print("\nNumber of date columns:", len(date_cols))

# -------------------------------
# 3. CREATE TIME SERIES
# -------------------------------
covid_ts = df[date_cols].sum(axis=0)

# convert index to datetime
covid_ts.index = pd.to_datetime(covid_ts.index)
covid_ts = covid_ts.sort_index()

# fill missing frequency
covid_ts = covid_ts.asfreq("D").fillna(0)

print("\nTime Series Sample:")
print(covid_ts.head())

# -------------------------------
# 4. DAILY CASES (DIFFERENCING)
# -------------------------------
daily_cases = covid_ts.diff().fillna(0)

print("\nDaily Cases Sample:")
print(daily_cases.head())

# -------------------------------
# 5. VISUALIZATION
# -------------------------------
plt.figure(figsize=(12,5))
plt.plot(covid_ts, label="Cumulative Cases")
plt.title("COVID-19 Cumulative Cases")
plt.xlabel("Date")
plt.ylabel("Cases")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(12,5))
plt.plot(daily_cases, label="Daily Cases", color="orange")
plt.title("COVID-19 Daily Cases")
plt.xlabel("Date")
plt.ylabel("Cases")
plt.legend()
plt.grid()
plt.show()

# -------------------------------
# 6. TRAIN-TEST SPLIT
# -------------------------------
train = daily_cases.iloc[:-30]
test = daily_cases.iloc[-30:]

print("\nTrain size:", len(train))
print("Test size:", len(test))

# -------------------------------
# 7. MODEL (EXPONENTIAL SMOOTHING)
# -------------------------------
model = ExponentialSmoothing(train, trend='add', seasonal=None)
fit_model = model.fit()

# -------------------------------
# 8. FORECAST
# -------------------------------
pred = fit_model.forecast(len(test))

# -------------------------------
# 9. EVALUATION
# -------------------------------
mae = mean_absolute_error(test, pred)
rmse = np.sqrt(mean_squared_error(test, pred))

print("\nMODEL PERFORMANCE")
print("MAE :", mae)
print("RMSE:", rmse)

# -------------------------------
# 10. ACTUAL VS PREDICTED
# -------------------------------
plt.figure(figsize=(12,5))
plt.plot(train.index, train, label="Train")
plt.plot(test.index, test, label="Actual")
plt.plot(test.index, pred, label="Predicted")
plt.title("Actual vs Predicted COVID Cases")
plt.xlabel("Date")
plt.ylabel("Cases")
plt.legend()
plt.grid()
plt.show()

# -------------------------------
# 11. FUTURE FORECAST
# -------------------------------
future_forecast = fit_model.forecast(15)

future_cumulative = covid_ts.iloc[-1] + future_forecast.cumsum()

print("\nFuture 15 Days Daily Forecast:")
print(future_forecast)

print("\nFuture 15 Days Cumulative Forecast:")
print(future_cumulative)

# -------------------------------
# 12. FUTURE PLOT
# -------------------------------
plt.figure(figsize=(12,5))
plt.plot(daily_cases[-100:], label="Last 100 Days")
plt.plot(future_forecast.index, future_forecast, label="Forecast")
plt.title("15-Day Forecast")
plt.xlabel("Date")
plt.ylabel("Cases")
plt.legend()
plt.grid()
plt.show()
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# 1. Load the data into a DataFrame
df = pd.read_csv('/Users/debabratabiswas/Downloads/apple_data.csv')

# --- THE CRITICAL FIXES ---
# 2. Rename the columns so 'CLOSE' actually exists!
df.columns = ['DATE', 'OPEN', 'HIGH', 'LOW', 'CLOSE', 'ADJ_CLOSE', 'VOLUME']

# 3. Convert 'DATE' to datetime and sort chronologically (Crucial for ARIMA!)
df['DATE'] = pd.to_datetime(df['DATE'], format='mixed')
df.sort_values('DATE', ascending=True, inplace=True)
# --------------------------

# 4. Now the ADF test will work perfectly on the 'CLOSE' column
result = adfuller(df['CLOSE'].dropna())

print('ADF Statistic: %f' % result[0])
print('p-value: %f' % result[1])
print('Critical Values:')
for key, value in result[4].items():
    print('\t%s: %.3f' % (key, value))

# Interpretation
if result[1] <= 0.05:
    print("The time series is likely stationary.")
else:
    print("The time series is likely not stationary. Differencing may be needed.")

    # 4. Apply First-Order Differencing (subtracting yesterday's price from today's)
# We drop the first NaN value because the first day has no "yesterday" to subtract from
df['DIFF_CLOSE'] = df['CLOSE'].diff().dropna()

# 5. Run the ADF test on the NEW differenced column
print("--- Testing Differenced Data ---")
result = adfuller(df['DIFF_CLOSE'].dropna())

print('ADF Statistic: %f' % result[0])
print('p-value: %f' % result[1])
print('Critical Values:')
for key, value in result[4].items():
    print('\t%s: %.3f' % (key, value))

# Interpretation
if result[1] <= 0.05:
    print("Success! The differenced time series is stationary.")
    print("This means your ARIMA 'd' parameter will be 1.")
else:
    print("Still not stationary. We might need second-order differencing.")

# --- FINDING p AND q ---
print("Generating ACF and PACF plots...")

# Create a figure with two subplots (one above the other)
fig, axes = plt.subplots(2, 1, figsize=(10, 8))

# Plot ACF on the top chart (helps find 'q')
plot_acf(df['DIFF_CLOSE'].dropna(), ax=axes[0], lags=40)
axes[0].set_title('Autocorrelation (ACF) - Use this to find "q"')

# Plot PACF on the bottom chart (helps find 'p')
# (We use method='ywm' to prevent a common statsmodels warning)
plot_pacf(df['DIFF_CLOSE'].dropna(), ax=axes[1], lags=40, method='ywm')
axes[1].set_title('Partial Autocorrelation (PACF) - Use this to find "p"')

# Add some spacing and show the charts!
plt.tight_layout()
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import warnings

# Ignore harmless statsmodels warnings to keep the terminal clean
warnings.filterwarnings("ignore")

# 1. Load the data
df = pd.read_csv('/Users/debabratabiswas/Downloads/apple_data.csv')

# 2. Rename columns and clean up dates
df.columns = ['DATE', 'OPEN', 'HIGH', 'LOW', 'CLOSE', 'ADJ_CLOSE', 'VOLUME']
df['DATE'] = pd.to_datetime(df['DATE'], format='mixed')

# 3. Sort chronologically and set the DATE as the index (Crucial for forecasting!)
df.sort_values('DATE', ascending=True, inplace=True)
df.set_index('DATE', inplace=True)

# 4. Build and train the ARIMA model
# We use order=(0, 1, 0) based on our ADF, ACF, and PACF tests
print("Training ARIMA(0, 1, 0) model...")
model = ARIMA(df['CLOSE'], order=(0, 1, 0))
model_fit = model.fit()

# 5. Print out the model summary if you want to see the math behind it
# print(model_fit.summary())

# 6. Forecast the next 5 days!
forecast_steps = 5
forecast = model_fit.forecast(steps=forecast_steps)

print("\n--- Apple Stock Forecast (Next 5 Days) ---")
print(forecast)

# --- PLOTTING THE FORECAST ---
plt.figure(figsize=(10, 6))

# Plot the last 30 days of actual data so we can see the recent trend
plt.plot(df.index[-30:], df['CLOSE'].iloc[-30:], label='Actual Price', color='blue', marker='o')

# Plot the 5 days of forecasted data
plt.plot(forecast.index, forecast, label='ARIMA Forecast', color='red', marker='x', linestyle='--')

plt.title('Apple Stock Price - 5 Day Forecast (ARIMA 0,1,0)')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True)

# Show the chart!
plt.show()
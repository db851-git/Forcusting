import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the data into a DataFrame
df = pd.read_csv('/Users/debabratabiswas/Downloads/apple_data.csv')

# 2. Rename those crazy long columns to something simple!
# We are replacing the whole sentences with standard names.
df.columns = ['DATE', 'OPEN', 'HIGH', 'LOW', 'CLOSE', 'ADJ_CLOSE', 'VOLUME']

# 3. Convert 'DATE' column to datetime 
df['DATE'] = pd.to_datetime(df['DATE'], format='mixed')

# 4. Drop rows with missing values
df.dropna(inplace=True)

# 5. Calculate Moving Average (Now 'CLOSE' works perfectly!)
df['Moving_Average'] = df['CLOSE'].rolling(window=20).mean()

# 6. Print the first 25 rows to check if it worked 
# (The first 19 rows of Moving_Average will be 'NaN' as it needs 20 days of data)
print("Success! Here is your data:")
print(df[['DATE', 'CLOSE', 'Moving_Average']].head(25))

# --- CALCULATE 50-DAY AND 200-DAY AVERAGES ---

# Calculate the 50-day moving average
df['MA_50'] = df['CLOSE'].rolling(window=50).mean()

# Calculate the 200-day moving average
df['MA_200'] = df['CLOSE'].rolling(window=200).mean()

# Print the last few rows to verify
print("Calculated 50 and 200-day averages! Here is the recent data:")
print(df[['DATE', 'CLOSE', 'MA_50', 'MA_200']].tail())



# --- NEW: PLOTTING THE DATA ---

# Set the size of the chart
plt.figure(figsize=(14, 7))

# Plot the actual closing price in blue
plt.plot(df['DATE'], df['CLOSE'], label='Apple Closing Price', color='blue', alpha=0.4)

# Plot the 20-Day Moving Average in red
plt.plot(df['DATE'], df['Moving_Average'], label='20-Day Moving Average', color='red', linewidth=2)
# Plot the 50-Day Moving Average in blue
plt.plot(df['DATE'], df['MA_50'], label='50-Day MA (Short-term)', color='blue', linewidth=2)

# Plot the 200-Day Moving Average in green
plt.plot(df['DATE'], df['MA_200'], label='200-Day MA (Long-term)', color='green', linewidth=2)

# Add titles and labels
plt.title('Apple Stock Price vs. 20-Day Moving Average')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True)

# Show the chart!
plt.show()


# Create a 'Signal' column
df['Signal'] = 0.0

# Generate signal when 20-day MA crosses above 50-day MA (Golden Cross)
df['Signal'][df['Moving_Average'][20:].index] = (
    df['Moving_Average'][20:] > df['MA_50'][20:]
).astype(int)

# You can add more complex logic here for sell signals or refine the buy logic
# This is a simplified example to get started with backtesting concept

# Print the recent data with signals
print("\nData with Signals:")
print(df[['DATE', 'CLOSE', 'Moving_Average', 'MA_50', 'Signal']].tail(25))

# Calculate daily returns
df['Daily_Return'] = df['CLOSE'].pct_change()

# Calculate strategy returns
df['Strategy_Return'] = df['Signal'] * df['Daily_Return']

# Calculate cumulative strategy returns
df['Cumulative_Strategy_Return'] = df['Strategy_Return'].cumsum()

# Print the cumulative returns
print("\nCumulative Strategy Returns:")
print(df[['DATE', 'CLOSE', 'Signal', 'Cumulative_Strategy_Return']].tail())



plt.figure(figsize=(12, 6))
plt.plot(df['DATE'], df['Cumulative_Strategy_Return'], label='Strategy Cumulative Returns', color='green')
plt.title('Backtested Strategy Performance')
plt.xlabel('Date')
plt.ylabel('Cumulative Returns')
plt.legend()
plt.grid(True)
plt.show()



# Set the size of the chart
plt.figure(figsize=(12, 6))

# Plot the actual closing price
plt.plot(df['DATE'], df['CLOSE'], label='Apple Closing Price', color='blue', alpha=0.5)

# Plot the 20-Day Moving Average
plt.plot(df['DATE'], df['Moving_Average'], label='20-Day MA', color='red', linewidth=2)

# Plot the 50-Day Moving Average
plt.plot(df['DATE'], df['MA_50'], label='50-Day MA', color='orange', linewidth=2)

# *** Add Buy and Sell Signals to the chart ***
# Filter for buy signals (Signal = 1)
buy_signals = df[df['Signal'] == 1]
plt.scatter(buy_signals['DATE'], buy_signals['CLOSE'], marker='^', color='green', s=100, label='Buy Signal')

# Note: A full sell signal (Signal = -1) was not explicitly created in the previous code,
# but if you add sell logic, you would filter and plot it similarly with marker='v' and color='red'.

# Add titles and labels
plt.title('Apple Stock Price with Moving Averages and Signals')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend(loc='upper left')
plt.grid(True)
plt.show()
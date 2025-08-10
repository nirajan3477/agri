import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
import pickle
import numpy as np

# Load dataset
df = pd.read_csv(r"C:\Users\DELL\Desktop\minor\Crop_RecommendationAndYield\Data-processed\agridata_csv_202110311352.csv")

# Filter data for a specific commodity
commodity_name = "Wheat"  # Example commodity

filtered_df = df[df['commodity_name'] == commodity_name].copy()

# Convert date column to datetime
filtered_df['date'] = pd.to_datetime(filtered_df['date'])

# Remove duplicate dates (keep first)
filtered_df = filtered_df.drop_duplicates(subset='date')

# Sort and set index
filtered_df = filtered_df.sort_values('date')
filtered_df.set_index('date', inplace=True)

# Set frequency and handle missing dates
filtered_df = filtered_df.asfreq('D')

# Fill missing modal_price with forward fill
filtered_df['modal_price'] = filtered_df['modal_price'].fillna(method='ffill')

# Time series data
price_series = filtered_df['modal_price']

# Train-test split
train_size = int(len(price_series) * 0.8)
train, test = price_series[:train_size], price_series[train_size:]

print(f"Training data size: {len(train)}")

# ARIMA model
model = ARIMA(train, order=(1, 1, 1))
arima_model = model.fit()

# Save model
model_filename = "arima_model.pkl"
with open(model_filename, 'wb') as file:
    pickle.dump(arima_model, file)
print(f"Model saved to {model_filename}")

# Forecast
with open(model_filename, 'rb') as file:
    loaded_model = pickle.load(file)

forecast = loaded_model.forecast(steps=len(test))

# Evaluate
mae = mean_absolute_error(test, forecast)
print(f"Mean Absolute Error (MAE): {mae}")

# Plot
plt.figure(figsize=(10, 5))
plt.plot(train.index, train, label='Train')
plt.plot(test.index, test, label='Test')
plt.plot(test.index, forecast, label='Forecast')
plt.legend()
plt.title(f'ARIMA Forecast of {commodity_name} Modal Price')
plt.xlabel('Date')
plt.ylabel('Modal Price')
plt.tight_layout()
plt.show()

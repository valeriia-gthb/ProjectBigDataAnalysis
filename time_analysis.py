import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense,Input


# Load orders and line items
orders_df = pd.read_csv("data/cleaned/orders.csv")
order_items_df = pd.read_csv("data/cleaned/order_items.csv")


# Add each order date to its line items
sales_df = order_items_df.merge(
    orders_df[["order_id", "order_date"]],
    on="order_id"
)

sales_df["order_date"] = pd.to_datetime(sales_df["order_date"])


# Summarize sales and distinct orders by week
weekly_sales = (
    sales_df
    .resample("W-SUN", on="order_date")
    .agg(
        sales=("line_total", "sum"),
        order_count=("order_id", "nunique")
    )
    .reset_index()
    .rename(columns={"order_date": "week_end"})
)

# Add an index for the weekly series
weekly_sales["WeekIndex"] = np.arange(len(weekly_sales))

print("\nСедмични продажби и брой поръчки:")
print(weekly_sales)


# Plot weekly sales and order counts
plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(weekly_sales["week_end"], weekly_sales["sales"])
plt.title("Седмични продажби")
plt.xlabel("Седмица")
plt.ylabel("Продажби")

plt.subplot(2, 1, 2)
plt.plot(weekly_sales["week_end"], weekly_sales["order_count"])
plt.title("Брой поръчки по седмици")
plt.xlabel("Седмица")
plt.ylabel("Брой поръчки")

plt.show()


# Compare average weekly sales by calendar month
weekly_sales["month"] = weekly_sales["week_end"].dt.month
seasonality = weekly_sales.groupby("month")["sales"].mean()

plt.figure(figsize=(10, 5))
plt.bar(seasonality.index, seasonality.values)
plt.title("Средни седмични продажби по месеци")
plt.xlabel("Месец")
plt.ylabel("Продажби")
plt.show()


# Keep the training and test periods in chronological order
split_index = int(len(weekly_sales) * 0.8)
train = weekly_sales.iloc[:split_index]
test = weekly_sales.iloc[split_index:]

sales_train = train["sales"]
sales_test = test["sales"]


# Naive baseline: carry forward the last training value
naive_forecast = np.repeat(sales_train.iloc[-1], len(test))


# Rolling mean baseline using the last four weeks
rolling_forecast = np.repeat(sales_train.tail(4).mean(), len(test))


# Fit a linear trend using the week index
linear_model = LinearRegression()
linear_model.fit(train[["WeekIndex"]], sales_train)
linear_forecast = linear_model.predict(test[["WeekIndex"]])


# Scale the training values for the LSTM
train_values = sales_train.values.reshape(-1, 1)

scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_values)


# Create sequences from four weeks
def create_sequences(data, window_size):
    X = []
    y = []

    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)


window_size = 4
x_lstm, y_lstm = create_sequences(train_scaled, window_size)


# Build and train a small LSTM model
lstm_model = Sequential()
lstm_model.add(Input(shape=(window_size, 1)))
lstm_model.add(LSTM(8))
lstm_model.add(Dense(1))
lstm_model.compile(optimizer="adam", loss="mse")
lstm_model.fit(x_lstm, y_lstm, epochs=50, verbose=0)


# Predict the test weeks one at a time
history = train_scaled.flatten().tolist()
lstm_scaled_forecast = []

for _ in range(len(test)):
    last_weeks = np.array(
        history[-window_size:]
    ).reshape(1, window_size, 1)

    next_week = lstm_model.predict(last_weeks, verbose=0)[0, 0]
    lstm_scaled_forecast.append(next_week)
    history.append(next_week)

lstm_forecast = scaler.inverse_transform(
    np.array(lstm_scaled_forecast).reshape(-1, 1)
).flatten()


# Collect the forecasts for comparison
forecasts = {
    "Naive": naive_forecast,
    "Rolling mean": rolling_forecast,
    "Linear regression": linear_forecast,
    "LSTM": lstm_forecast
}


# Compare each method with MAE, MSE and RMSE
print("\nГрешки на прогнозите:")

for name, forecast in forecasts.items():
    mae = mean_absolute_error(sales_test, forecast)
    mse = mean_squared_error(sales_test, forecast)
    rmse = np.sqrt(mse)

    print(f"\n{name}")
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)



# Plot actual sales and forecasts
plt.figure(figsize=(12, 6))

plt.plot(train["week_end"], sales_train, label="Обучение")
plt.plot(test["week_end"], sales_test, label="Реални продажби")

for name, forecast in forecasts.items():
    plt.plot(test["week_end"], forecast, label=name)

plt.title("Прогноза на седмичните продажби")
plt.xlabel("Седмица")
plt.ylabel("Продажби")
plt.legend()
plt.show()

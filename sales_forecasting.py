
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

sns.set_style("whitegrid")

# 1. LOAD DATASET


print("Loading Dataset...")

df = pd.read_csv("Sample - Superstore.csv", encoding='latin1')

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

# 2. DATA CLEANING

print("\nChecking Missing Values...")

print(df.isnull().sum())

df.drop_duplicates(inplace=True)

print("\nShape After Removing Duplicates:")
print(df.shape)


# 3. DATE CONVERSION


df['Order Date'] = pd.to_datetime(df['Order Date'])


# 4. FEATURE ENGINEERING


df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month
df['Day'] = df['Order Date'].dt.day
df['Weekday'] = df['Order Date'].dt.weekday
df['Quarter'] = df['Order Date'].dt.quarter

print("\nFeature Engineering Complete")


# 5. DAILY SALES TREND


print("\nCreating Daily Sales Graph...")

daily_sales = df.groupby('Order Date')['Sales'].sum()

plt.figure(figsize=(12, 6))
daily_sales.plot()

plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.tight_layout()

plt.savefig("daily_sales_trend.png")
plt.close()

print("Saved: daily_sales_trend.png")

# 6. MONTHLY SALES TREND


print("\nCreating Monthly Sales Graph...")

monthly_sales = df.resample('ME', on='Order Date')['Sales'].sum()

plt.figure(figsize=(12, 6))
monthly_sales.plot(marker='o')

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")

plt.tight_layout()

plt.savefig("monthly_sales_trend.png")
plt.close()

print("Saved: monthly_sales_trend.png")


# 7. FEATURE SELECTION


features = [
    'Year',
    'Month',
    'Day',
    'Weekday',
    'Quantity',
    'Discount'
]

X = df[features]
y = df['Sales']


# 8. TRAIN TEST SPLIT


print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# 9. MODEL TRAINING


print("\nTraining Random Forest Model...")

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model Training Completed")

# 10. PREDICTIONS

print("\nGenerating Predictions...")

predictions = model.predict(X_test)

print("Predictions Generated")

# 11. MODEL EVALUATION


mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("-" * 40)
print("MAE  :", round(mae, 2))
print("RMSE :", round(rmse, 2))
print("R2   :", round(r2, 4))

# 12. ACTUAL VS PREDICTED GRAPH


print("\nCreating Actual vs Predicted Graph...")

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.6
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.tight_layout()

plt.savefig("actual_vs_predicted.png")
plt.close()

print("Saved: actual_vs_predicted.png")

# 13. FEATURE IMPORTANCE


importance = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance)

plt.figure(figsize=(8, 5))

plt.bar(
    importance['Feature'],
    importance['Importance']
)

plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.tight_layout()

plt.savefig("feature_importance.png")
plt.close()

print("Saved: feature_importance.png")

# 14. FUTURE FORECAST


print("\nGenerating Future Forecast...")

future_days = 30

future_df = pd.DataFrame({
    'Year': [2026] * future_days,
    'Month': [7] * future_days,
    'Day': list(range(1, future_days + 1)),
    'Weekday': [i % 7 for i in range(future_days)],
    'Quantity': [3] * future_days,
    'Discount': [0.10] * future_days
})

future_df['Forecasted Sales'] = model.predict(future_df)

print("\nFuture Forecast Sample:")
print(future_df.head())

# 15. FUTURE FORECAST GRAPH

plt.figure(figsize=(12, 6))

plt.plot(
    future_df['Day'],
    future_df['Forecasted Sales'],
    marker='o'
)

plt.title("30-Day Future Sales Forecast")
plt.xlabel("Day")
plt.ylabel("Forecasted Sales")

plt.tight_layout()

plt.savefig("future_forecast.png")
plt.close()

print("Saved: future_forecast.png")


# 16. SAVE FORECAST CSV

future_df.to_csv(
    "future_sales_forecast.csv",
    index=False
)

print("\nForecast CSV Saved")
print("File: future_sales_forecast.csv")


# 17. BUSINESS INSIGHTS


print("\nBUSINESS INSIGHTS")
print("-" * 40)
print("1. Sales forecasting helps inventory planning.")
print("2. Forecasts reduce stockouts and overstocking.")
print("3. Staffing can be adjusted based on demand.")
print("4. Marketing campaigns can target low-sales periods.")
print("5. Forecasting improves business decision making.")

print("\nPROJECT COMPLETED SUCCESSFULLY")
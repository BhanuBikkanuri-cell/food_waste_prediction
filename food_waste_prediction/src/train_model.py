"""
Food Waste Prediction System
Random Forest forecasting model with lag-based feature engineering to predict
daily canteen meal demand, reducing over-preparation (and thus food waste).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

DATA_PATH = "/home/claude/food_waste_prediction/data/canteen_demand.csv"
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# ---------------------------------------------------------
# Feature Engineering: lag features + rolling stats + calendar features
# ---------------------------------------------------------
for lag in [1, 2, 3, 7, 14]:
    df[f"lag_{lag}"] = df["meals_consumed"].shift(lag)

df["rolling_mean_7"] = df["meals_consumed"].shift(1).rolling(window=7).mean()
df["rolling_mean_14"] = df["meals_consumed"].shift(1).rolling(window=14).mean()
df["rolling_std_7"] = df["meals_consumed"].shift(1).rolling(window=7).std()

df["day_of_week_num"] = pd.to_datetime(df["date"]).dt.dayofweek
df["day_of_month"] = pd.to_datetime(df["date"]).dt.day
df["week_of_year"] = pd.to_datetime(df["date"]).dt.isocalendar().week.astype(int)

feature_cols = [
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
    "rolling_mean_7", "rolling_mean_14", "rolling_std_7",
    "day_of_week_num", "day_of_month", "week_of_year",
    "is_weekend", "is_exam_period", "is_festival", "is_special_menu", "is_vacation",
]

model_df = df.dropna(subset=feature_cols + ["meals_consumed"]).reset_index(drop=True)

# ---------------------------------------------------------
# Train/test split - chronological (last 60 days as test, like a real forecast horizon)
# ---------------------------------------------------------
TEST_DAYS = 60
train_df = model_df.iloc[:-TEST_DAYS].copy()
test_df = model_df.iloc[-TEST_DAYS:].copy()

X_train, y_train = train_df[feature_cols], train_df["meals_consumed"]
X_test, y_test = test_df[feature_cols], test_df["meals_consumed"]

# ---------------------------------------------------------
# Model: Random Forest Regressor
# ---------------------------------------------------------
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
test_df["predicted_demand"] = np.round(preds)

# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mape = mean_absolute_percentage_error(y_test, preds) * 100

print("=== Model Evaluation (last 60 days, held-out test set) ===")
print(f"MAE:  {mae:.2f} meals")
print(f"RMSE: {rmse:.2f} meals")
print(f"MAPE: {mape:.2f}%")

# ---------------------------------------------------------
# Waste comparison: naive (rolling avg + 15% buffer) vs model-driven prep
# ---------------------------------------------------------
# Model-driven prep: predicted demand + small 5% safety buffer (much tighter than naive 15%)
test_df["meals_prepared_model"] = np.ceil(test_df["predicted_demand"] * 1.05)
test_df["waste_model"] = (test_df["meals_prepared_model"] - test_df["meals_consumed"]).clip(lower=0)

naive_waste_total = test_df["waste_naive"].sum()
model_waste_total = test_df["waste_model"].sum()
reduction_pct = (naive_waste_total - model_waste_total) / naive_waste_total * 100

print("\n=== Waste Reduction Impact (test period, 60 days) ===")
print(f"Naive practice total waste:  {naive_waste_total:.0f} meals")
print(f"Model-driven total waste:    {model_waste_total:.0f} meals")
print(f"Waste reduction:             {reduction_pct:.1f}%")

# ---------------------------------------------------------
# Feature importance
# ---------------------------------------------------------
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print("\n=== Top Feature Importances ===")
print(importance_df.head(8).to_string(index=False))

# Save outputs for dashboard/visualization
test_df.to_csv("/home/claude/food_waste_prediction/outputs/test_predictions.csv", index=False)
importance_df.to_csv("/home/claude/food_waste_prediction/outputs/feature_importance.csv", index=False)

summary = {
    "mae": mae, "rmse": rmse, "mape": mape,
    "naive_waste_total": naive_waste_total,
    "model_waste_total": model_waste_total,
    "reduction_pct": reduction_pct,
}
pd.DataFrame([summary]).to_csv("/home/claude/food_waste_prediction/outputs/summary_metrics.csv", index=False)
print("\nSaved: test_predictions.csv, feature_importance.csv, summary_metrics.csv")

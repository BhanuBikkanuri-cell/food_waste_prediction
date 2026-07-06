"""Export clean, Power BI-ready tables from the food waste prediction results."""
import pandas as pd

test_df = pd.read_csv("/home/claude/food_waste_prediction/outputs/test_predictions.csv", parse_dates=["date"])
full_df = pd.read_csv("/home/claude/food_waste_prediction/data/canteen_demand.csv", parse_dates=["date"])

# Power BI fact table: one row per day with actual, predicted, waste (naive vs model)
powerbi_fact = test_df[[
    "date", "day_of_week", "month", "is_weekend", "is_exam_period",
    "is_festival", "is_special_menu", "is_vacation",
    "meals_consumed", "predicted_demand", "meals_prepared_naive",
    "meals_prepared_model", "waste_naive", "waste_model"
]].copy()
powerbi_fact["waste_saved"] = powerbi_fact["waste_naive"] - powerbi_fact["waste_model"]
powerbi_fact["waste_reduction_pct"] = (
    powerbi_fact["waste_saved"] / powerbi_fact["waste_naive"].replace(0, 1) * 100
).round(1)

powerbi_fact.to_excel("/home/claude/food_waste_prediction/outputs/PowerBI_FoodWaste_Fact.xlsx", index=False, sheet_name="DailyDemandWaste")

# Summary table for KPI cards
summary = pd.read_csv("/home/claude/food_waste_prediction/outputs/summary_metrics.csv")
summary.to_excel("/home/claude/food_waste_prediction/outputs/PowerBI_FoodWaste_Summary.xlsx", index=False, sheet_name="KPISummary")

print("Exported Power BI-ready Excel files.")
print(powerbi_fact.head())

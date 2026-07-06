import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

plt.style.use("seaborn-v0_8-whitegrid")

test_df = pd.read_csv("/home/claude/food_waste_prediction/outputs/test_predictions.csv", parse_dates=["date"])
importance_df = pd.read_csv("/home/claude/food_waste_prediction/outputs/feature_importance.csv")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("AI Food Waste Prediction System — Model Performance Dashboard", fontsize=15, fontweight="bold")

# 1. Actual vs Predicted demand
ax = axes[0, 0]
ax.plot(test_df["date"], test_df["meals_consumed"], label="Actual Demand", color="#2c3e50", linewidth=2)
ax.plot(test_df["date"], test_df["predicted_demand"], label="Predicted Demand", color="#e74c3c", linewidth=2, linestyle="--")
ax.set_title("Actual vs Predicted Meal Demand (60-day test period)")
ax.set_ylabel("Meals")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.tick_params(axis="x", rotation=45)

# 2. Waste comparison: naive vs model-driven
ax = axes[0, 1]
ax.plot(test_df["date"], test_df["waste_naive"], label="Naive Practice Waste", color="#e67e22", linewidth=2)
ax.plot(test_df["date"], test_df["waste_model"], label="Model-Driven Waste", color="#27ae60", linewidth=2)
ax.fill_between(test_df["date"], test_df["waste_naive"], test_df["waste_model"], color="#2ecc71", alpha=0.15)
ax.set_title("Daily Food Waste: Naive Practice vs Model-Driven Prep")
ax.set_ylabel("Meals Wasted")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.tick_params(axis="x", rotation=45)

# 3. Total waste bar comparison
ax = axes[1, 0]
totals = [test_df["waste_naive"].sum(), test_df["waste_model"].sum()]
bars = ax.bar(["Naive Practice", "Model-Driven"], totals, color=["#e67e22", "#27ae60"], width=0.5)
ax.set_title("Total Waste Over Test Period (60 days)")
ax.set_ylabel("Total Meals Wasted")
for bar, val in zip(bars, totals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 100, f"{val:.0f}", ha="center", fontweight="bold")
reduction_pct = (totals[0] - totals[1]) / totals[0] * 100
ax.text(0.5, max(totals)*0.5, f"↓ {reduction_pct:.1f}% waste\nreduction", ha="center",
        fontsize=13, fontweight="bold", color="#27ae60",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#27ae60"))

# 4. Feature importance
ax = axes[1, 1]
top_features = importance_df.head(8).sort_values("importance")
ax.barh(top_features["feature"], top_features["importance"], color="#3498db")
ax.set_title("Top Feature Importances (Random Forest)")
ax.set_xlabel("Importance")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("/home/claude/food_waste_prediction/outputs/dashboard.png", dpi=150, bbox_inches="tight")
print("Saved dashboard.png")

"""
Streamlit demo app for the AI Food Waste Prediction System.
Run with: streamlit run app.py
"""
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="AI Food Waste Prediction System", layout="wide")

st.title("🍽️ AI Food Waste Prediction System")
st.caption("Predict daily canteen demand to reduce over-preparation and food waste.")

DATA_PATH = "../data/canteen_demand.csv"

@st.cache_data
def load_and_train():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    for lag in [1, 2, 3, 7, 14]:
        df[f"lag_{lag}"] = df["meals_consumed"].shift(lag)
    df["rolling_mean_7"] = df["meals_consumed"].shift(1).rolling(7).mean()
    df["rolling_mean_14"] = df["meals_consumed"].shift(1).rolling(14).mean()
    df["rolling_std_7"] = df["meals_consumed"].shift(1).rolling(7).std()
    df["day_of_week_num"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    feature_cols = [
        "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
        "rolling_mean_7", "rolling_mean_14", "rolling_std_7",
        "day_of_week_num", "day_of_month", "week_of_year",
        "is_weekend", "is_exam_period", "is_festival", "is_special_menu", "is_vacation",
    ]
    model_df = df.dropna(subset=feature_cols + ["meals_consumed"]).reset_index(drop=True)
    train_df = model_df.iloc[:-60]
    test_df = model_df.iloc[-60:].copy()

    model = RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1)
    model.fit(train_df[feature_cols], train_df["meals_consumed"])
    test_df["predicted_demand"] = np.round(model.predict(test_df[feature_cols]))
    test_df["meals_prepared_model"] = np.ceil(test_df["predicted_demand"] * 1.05)
    test_df["waste_model"] = (test_df["meals_prepared_model"] - test_df["meals_consumed"]).clip(lower=0)
    return df, test_df, model, feature_cols

df, test_df, model, feature_cols = load_and_train()

tab1, tab2, tab3 = st.tabs(["📈 Forecast Dashboard", "🔮 Predict Tomorrow", "📊 Model Insights"])

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    naive_waste = test_df["waste_naive"].sum()
    model_waste = test_df["waste_model"].sum()
    reduction = (naive_waste - model_waste) / naive_waste * 100
    col1.metric("Naive Practice Waste (60d)", f"{naive_waste:.0f} meals")
    col2.metric("Model-Driven Waste (60d)", f"{model_waste:.0f} meals", delta=f"-{reduction:.1f}%")
    col3.metric("Avg Daily Demand", f"{test_df['meals_consumed'].mean():.0f} meals")
    col4.metric("Forecast MAPE", f"{(abs(test_df['predicted_demand']-test_df['meals_consumed'])/test_df['meals_consumed']).mean()*100:.1f}%")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(test_df["date"], test_df["meals_consumed"], label="Actual", color="#2c3e50")
    ax.plot(test_df["date"], test_df["predicted_demand"], label="Predicted", color="#e74c3c", linestyle="--")
    ax.legend(); ax.set_ylabel("Meals"); ax.set_title("Actual vs Predicted Demand")
    st.pyplot(fig)

    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.plot(test_df["date"], test_df["waste_naive"], label="Naive Waste", color="#e67e22")
    ax2.plot(test_df["date"], test_df["waste_model"], label="Model Waste", color="#27ae60")
    ax2.fill_between(test_df["date"], test_df["waste_naive"], test_df["waste_model"], color="#2ecc71", alpha=0.15)
    ax2.legend(); ax2.set_ylabel("Meals Wasted"); ax2.set_title("Waste: Naive vs Model-Driven")
    st.pyplot(fig2)

with tab2:
    st.subheader("Predict tomorrow's meal demand")
    c1, c2, c3 = st.columns(3)
    last_row = df.iloc[-1]
    lag_1 = c1.number_input("Yesterday's meals consumed", value=int(last_row["meals_consumed"]))
    dow = c2.selectbox("Day of week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
    is_weekend = 1 if dow in ["Saturday", "Sunday"] else 0
    is_exam = c3.checkbox("Exam period?")
    is_festival = c1.checkbox("Festival/holiday?")
    is_special = c2.checkbox("Special menu planned?")
    is_vacation = c3.checkbox("Vacation period?")

    if st.button("Predict Demand"):
        recent = df["meals_consumed"].tail(14).tolist()
        input_row = {
            "lag_1": lag_1, "lag_2": recent[-2] if len(recent) > 1 else lag_1,
            "lag_3": recent[-3] if len(recent) > 2 else lag_1,
            "lag_7": recent[-7] if len(recent) > 6 else lag_1,
            "lag_14": recent[0] if len(recent) > 13 else lag_1,
            "rolling_mean_7": np.mean(recent[-7:]), "rolling_mean_14": np.mean(recent),
            "rolling_std_7": np.std(recent[-7:]),
            "day_of_week_num": ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"].index(dow),
            "day_of_month": 15, "week_of_year": 20,
            "is_weekend": is_weekend, "is_exam_period": int(is_exam),
            "is_festival": int(is_festival), "is_special_menu": int(is_special), "is_vacation": int(is_vacation),
        }
        X_input = pd.DataFrame([input_row])[feature_cols]
        pred = model.predict(X_input)[0]
        prep = np.ceil(pred * 1.05)
        st.success(f"Predicted demand: **{pred:.0f} meals** → Recommended prep quantity: **{prep:.0f} meals** (5% buffer)")

with tab3:
    st.subheader("Feature Importance")
    importance_df = pd.DataFrame({"feature": feature_cols, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
    st.bar_chart(importance_df.set_index("feature"))
    st.dataframe(importance_df, use_container_width=True)

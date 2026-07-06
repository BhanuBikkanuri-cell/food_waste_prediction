"""
Generate synthetic daily food demand data for a college hostel/canteen.
Mirrors real-world patterns: day-of-week effects, semester/vacation seasonality,
exam-period spikes, festival dips, enrollment growth trend, and random noise.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

START_DATE = "2023-06-01"
NUM_DAYS = 730  # 2 academic years

dates = pd.date_range(start=START_DATE, periods=NUM_DAYS, freq="D")

rows = []
base_students = 1200  # baseline students eating at hostel mess

for i, date in enumerate(dates):
    day_of_week = date.dayofweek  # 0=Mon ... 6=Sun
    month = date.month
    day_of_year = date.dayofyear

    # ---- Enrollment growth trend (slow linear increase) ----
    trend = base_students + i * 0.15

    # ---- Day-of-week effect ----
    # Weekends: more students go out / order outside food -> lower mess demand
    dow_effect = {0: 1.00, 1: 1.02, 2: 1.03, 3: 1.02, 4: 1.00, 5: 0.72, 6: 0.68}[day_of_week]

    # ---- Semester vs vacation seasonality ----
    # Vacation months: Dec (mid-late), May-June (summer break) -> much lower demand
    if month in [5, 6] or (month == 12 and date.day > 15):
        seasonal_factor = 0.35
    elif month in [1, 7]:  # semester start ramp-up
        seasonal_factor = 0.85
    else:
        seasonal_factor = 1.0

    # ---- Exam period spike (mid-semester, students skip outside food) ----
    is_exam_period = (month in [3, 9] and 10 <= date.day <= 25)
    exam_effect = 1.12 if is_exam_period else 1.0

    # ---- Festival / holiday dip (random sparse days with big drop) ----
    festival_effect = 1.0
    if date.day in [15, 26] and month in [1, 8, 10]:  # Republic Day, Independence Day, Diwali-ish
        festival_effect = 0.45

    # ---- Special promotion / event days (mess announces special menu) ----
    is_special_menu = np.random.rand() < 0.05
    promo_effect = 1.18 if is_special_menu else 1.0

    # ---- Weather proxy (monsoon months slightly reduce outside food -> more mess demand) ----
    weather_effect = 1.05 if month in [7, 8, 9] else 1.0

    # ---- Combine ----
    expected_demand = (
        trend
        * dow_effect
        * seasonal_factor
        * exam_effect
        * festival_effect
        * promo_effect
        * weather_effect
    )

    # ---- Add noise ----
    noise = np.random.normal(0, expected_demand * 0.05)
    meals_consumed = max(0, expected_demand + noise)

    # ---- Simulate current (naive) kitchen practice: fixed prep based on simple 7-day rolling avg,
    # with a safety margin -> this is the SOURCE of waste we want to reduce ----
    rows.append({
        "date": date,
        "day_of_week": date.day_name(),
        "month": month,
        "is_weekend": 1 if day_of_week >= 5 else 0,
        "is_exam_period": int(is_exam_period),
        "is_festival": int(festival_effect < 1.0),
        "is_special_menu": int(is_special_menu),
        "is_vacation": int(seasonal_factor < 0.9),
        "meals_consumed": round(meals_consumed),
    })

df = pd.DataFrame(rows)

# Naive current practice: kitchen prepares based on trailing 14-day average + 15% safety buffer
df["meals_prepared_naive"] = (
    df["meals_consumed"].rolling(window=14, min_periods=1).mean() * 1.15
).round()
# Fill early NaNs from rolling window with a sensible default
df["meals_prepared_naive"] = df["meals_prepared_naive"].fillna(base_students)

df["waste_naive"] = (df["meals_prepared_naive"] - df["meals_consumed"]).clip(lower=0)

df.to_csv("/home/claude/food_waste_prediction/data/canteen_demand.csv", index=False)
print(df.shape)
print(df.head())
print("\nNaive practice avg daily waste (meals):", df["waste_naive"].mean().round(1))
print("Naive practice total waste over 2 years:", df["waste_naive"].sum().round(0))

# AI Food Waste Prediction System

Predicts daily canteen/hostel meal demand using time-series forecasting to reduce
over-preparation and food waste — built as an extension of the same forecasting
methodology used in the Sales Forecasting Business Insights Dashboard project
(Random Forest + lag-based feature engineering).

## Problem

Hostel/college canteens typically prepare meals based on rough historical averages
plus a large "safety margin," leading to significant daily food waste. This project
builds a demand forecasting model so kitchens can prepare closer to actual demand.

## Approach

1. **Synthetic data generation** (`src/generate_data.py`)
   Simulates 2 years of daily meal demand with realistic patterns: day-of-week
   effects, semester/vacation seasonality, exam-period spikes, festival dips,
   special-menu promotions, and gradual enrollment growth — plus a naive
   "current practice" baseline (14-day rolling average + 15% safety buffer) to
   benchmark against.

2. **Feature engineering** (`src/train_model.py`)
   - Lag features: 1, 2, 3, 7, 14 days
   - Rolling mean/std (7-day, 14-day windows)
   - Calendar features: day of week, day of month, week of year
   - Event flags: weekend, exam period, festival, special menu, vacation

3. **Model**: Random Forest Regressor (300 trees, max depth 10), trained on all
   but the last 60 days, evaluated on that held-out period as a realistic
   forecast horizon.

4. **Waste comparison**: model-driven prep (predicted demand + 5% buffer) vs.
   naive practice (rolling average + 15% buffer).

## Results (test period, last 60 days)

| Metric | Value |
|---|---|
| MAE | ~56 meals |
| RMSE | ~80 meals |
| MAPE | ~8% |
| Waste reduction vs. naive practice | **~81%** |

Top predictive features: previous day's demand (lag_1), weekend flag, day of
week, 7-day lag, and vacation period — consistent with real-world canteen
demand drivers.

## Files

```
food_waste_prediction/
├── data/
│   └── canteen_demand.csv          # synthetic historical demand data
├── src/
│   ├── generate_data.py            # synthetic data generator
│   ├── train_model.py              # feature engineering + RF model + evaluation
│   └── visualize.py                # dashboard chart generation
├── outputs/
│   ├── test_predictions.csv        # actual vs predicted, per day
│   ├── feature_importance.csv
│   ├── summary_metrics.csv
│   └── dashboard.png                # 4-panel results dashboard
└── README.md
```

## How to run

```bash
python3 src/generate_data.py
python3 src/train_model.py
python3 src/visualize.py
```

## Next steps / extensions

- Swap synthetic data for a real cafeteria/POS dataset if available.
- Feed `test_predictions.csv` into Power BI for an interactive actual-vs-predicted
  dashboard (matches the BI workflow used in the Sales Forecasting project).
- Add a Streamlit front-end so kitchen staff can view tomorrow's predicted
  demand each morning.
- Try XGBoost/LightGBM and compare against the Random Forest baseline.

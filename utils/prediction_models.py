"""
Machine-learning and statistical rainfall prediction utilities
for Rainfall Intelligence – Lahore.

Uses chronological train/test splits (never leaks future data into training).
Provides:
- Seasonal / Historical Mean Baseline
- Linear Regression (with lag & cyclical seasonal features)
- Random Forest Regression
- Gradient Boosting Regression

Clearly distinguishes observed measurements from model projections.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def run_monthly_forecast(
    df: pd.DataFrame,
    station: str = "All Stations (Lahore Mean)",
    forecast_months: int = 12,
    test_ratio: float = 0.2,
) -> Dict[str, Any]:
    """
    Fit and evaluate chronological monthly rainfall forecasting models.
    Requires at least 24 monthly observations so 12-month seasonal lags can be built.
    """
    if df is None or df.empty:
        return {"available": False, "reason": "No dataset loaded."}

    sub = df.dropna(subset=["Year", "Month", "Rainfall_mm"]).copy()
    if station != "All Stations (Lahore Mean)":
        sub = sub[sub["Station_Name"] == station]

    if sub.empty:
        return {
            "available": False,
            "reason": (
                f"No monthly observations are available for '{station}'. "
                "Annual-only datasets cannot be used for monthly forecasting."
            ),
        }

    monthly_ts = (
        sub.groupby(["Year", "Month"], as_index=False)["Rainfall_mm"]
        .mean()
        .sort_values(["Year", "Month"])
        .reset_index(drop=True)
    )
    monthly_ts["Period"] = monthly_ts.apply(lambda r: f"{int(r['Year'])}-{int(r['Month']):02d}", axis=1)

    if len(monthly_ts) < 24:
        return {
            "available": False,
            "reason": (
                f"Only {len(monthly_ts)} monthly observations exist for '{station}'. "
                "At least 24 monthly observations are required for reliable chronological "
                "lag-based forecasting without misleading results."
            ),
        }

    work = monthly_ts.copy()
    work["lag_1"] = work["Rainfall_mm"].shift(1)
    work["lag_2"] = work["Rainfall_mm"].shift(2)
    work["lag_3"] = work["Rainfall_mm"].shift(3)
    work["lag_12"] = work["Rainfall_mm"].shift(12)
    work["sin_m"] = np.sin(2.0 * np.pi * work["Month"] / 12.0)
    work["cos_m"] = np.cos(2.0 * np.pi * work["Month"] / 12.0)
    work["time_idx"] = np.arange(len(work))
    work = work.dropna().reset_index(drop=True)

    feature_cols = ["lag_1", "lag_2", "lag_3", "lag_12", "sin_m", "cos_m", "time_idx"]
    split_idx = max(int(len(work) * (1.0 - test_ratio)), 6)
    if len(work) - split_idx < 3:
        return {
            "available": False,
            "reason": "Too few observations remain for testing after building 12-month lag features.",
        }

    train = work.iloc[:split_idx]
    test = work.iloc[split_idx:]
    X_train, y_train = train[feature_cols].to_numpy(), train["Rainfall_mm"].to_numpy()
    X_test, y_test = test[feature_cols].to_numpy(), test["Rainfall_mm"].to_numpy()

    # Baseline: calendar-month mean from training period only
    month_means = train.groupby("Month")["Rainfall_mm"].mean().to_dict()
    global_mean = float(train["Rainfall_mm"].mean())
    pred_base = np.array([month_means.get(int(m), global_mean) for m in test["Month"]])

    # Linear Regression
    lr = LinearRegression().fit(X_train, y_train)
    pred_lr = np.maximum(lr.predict(X_test), 0.0)

    # Random Forest
    rf = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42).fit(X_train, y_train)
    pred_rf = np.maximum(rf.predict(X_test), 0.0)

    # Gradient Boosting
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42).fit(X_train, y_train)
    pred_gb = np.maximum(gb.predict(X_test), 0.0)

    def _eval(y_t: np.ndarray, y_p: np.ndarray) -> Dict[str, float]:
        return {
            "MAE (mm)": round(float(mean_absolute_error(y_t, y_p)), 2),
            "RMSE (mm)": round(float(np.sqrt(mean_squared_error(y_t, y_p))), 2),
            "R²": round(float(r2_score(y_t, y_p)), 4),
        }

    metrics = {
        "Seasonal Baseline": _eval(y_test, pred_base),
        "Linear Regression": _eval(y_test, pred_lr),
        "Random Forest": _eval(y_test, pred_rf),
        "Gradient Boosting": _eval(y_test, pred_gb),
    }
    best_model = min(metrics.keys(), key=lambda m: metrics[m]["RMSE (mm)"])

    # Refit all ML models on full history for recursive future projection
    X_all, y_all = work[feature_cols].to_numpy(), work["Rainfall_mm"].to_numpy()
    lr_full = LinearRegression().fit(X_all, y_all)
    rf_full = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42).fit(X_all, y_all)
    gb_full = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42).fit(X_all, y_all)
    full_month_means = monthly_ts.groupby("Month")["Rainfall_mm"].mean().to_dict()

    hist_vals: List[float] = list(monthly_ts["Rainfall_mm"].to_numpy(dtype=float))
    cur_y = int(monthly_ts["Year"].iloc[-1])
    cur_m = int(monthly_ts["Month"].iloc[-1])
    last_t = int(work["time_idx"].iloc[-1])

    future_records = []
    for step in range(1, forecast_months + 1):
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
        x_f = np.array([[
            hist_vals[-1],
            hist_vals[-2],
            hist_vals[-3],
            hist_vals[-12],
            np.sin(2.0 * np.pi * cur_m / 12.0),
            np.cos(2.0 * np.pi * cur_m / 12.0),
            last_t + step,
        ]])
        p_base = float(full_month_means.get(cur_m, global_mean))
        p_lr = max(float(lr_full.predict(x_f)[0]), 0.0)
        p_rf = max(float(rf_full.predict(x_f)[0]), 0.0)
        p_gb = max(float(gb_full.predict(x_f)[0]), 0.0)

        # Advance recursive lag using the best test-performing model
        step_val = {
            "Seasonal Baseline": p_base,
            "Linear Regression": p_lr,
            "Random Forest": p_rf,
            "Gradient Boosting": p_gb,
        }[best_model]
        hist_vals.append(step_val)

        future_records.append({
            "Period": f"{cur_y}-{cur_m:02d}",
            "Seasonal Baseline (mm)": round(p_base, 2),
            "Linear Regression (mm)": round(p_lr, 2),
            "Random Forest (mm)": round(p_rf, 2),
            "Gradient Boosting (mm)": round(p_gb, 2),
        })

    test_df = pd.DataFrame({
        "Period": test["Period"].values,
        "Observed (mm)": np.round(y_test, 2),
        "Seasonal Baseline (mm)": np.round(pred_base, 2),
        "Linear Regression (mm)": np.round(pred_lr, 2),
        "Random Forest (mm)": np.round(pred_rf, 2),
        "Gradient Boosting (mm)": np.round(pred_gb, 2),
    })

    return {
        "available": True,
        "station": station,
        "train_months": int(len(train)),
        "test_months": int(len(test)),
        "metrics": metrics,
        "best_model": best_model,
        "history_df": monthly_ts[["Period", "Rainfall_mm"]].copy(),
        "test_df": test_df,
        "future_df": pd.DataFrame(future_records),
        "disclaimer": (
            "These projections are statistical and machine-learning estimates based strictly on "
            "historical monthly patterns in your uploaded file. They are NOT operational weather "
            "forecasts or guaranteed future rainfall."
        ),
    }

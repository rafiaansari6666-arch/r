"""
Historical rainfall statistics, anomalies, and trend tests
(Linear regression, Mann-Kendall test, Sen's slope estimator)
for Rainfall Intelligence – Lahore.
"""

from __future__ import annotations

import calendar
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

SEASON_MAP: Dict[int, str] = {
    12: "Winter (DJF)",
    1: "Winter (DJF)",
    2: "Winter (DJF)",
    3: "Pre-Monsoon (MAM)",
    4: "Pre-Monsoon (MAM)",
    5: "Pre-Monsoon (MAM)",
    6: "Monsoon (JJAS)",
    7: "Monsoon (JJAS)",
    8: "Monsoon (JJAS)",
    9: "Monsoon (JJAS)",
    10: "Post-Monsoon (ON)",
    11: "Post-Monsoon (ON)",
}
SEASON_ORDER = ["Winter (DJF)", "Pre-Monsoon (MAM)", "Monsoon (JJAS)", "Post-Monsoon (ON)"]


def add_season_column(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a 'Season' column derived from Month."""
    out = df.copy()
    if "Month" in out.columns:
        out["Season"] = out["Month"].apply(
            lambda m: SEASON_MAP.get(int(m)) if pd.notna(m) else None
        )
    else:
        out["Season"] = None
    return out


def compute_annual_station_totals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute annual rainfall totals per station-year, then summarize across stations
    so annual totals are never confused with monthly observation averages.
    """
    valid = df.dropna(subset=["Year", "Rainfall_mm"]).copy()
    if valid.empty:
        return pd.DataFrame(
            columns=["Year", "Mean_Annual_Total_mm", "Sum_All_Stations_mm", "Stations", "Std_Dev_mm", "Min_mm", "Max_mm"]
        )
    station_yr = (
        valid.groupby(["Station_Name", "Year"], as_index=False)["Rainfall_mm"]
        .sum()
    )
    annual = (
        station_yr.groupby("Year", as_index=False)["Rainfall_mm"]
        .agg(
            Mean_Annual_Total_mm="mean",
            Sum_All_Stations_mm="sum",
            Stations="count",
            Std_Dev_mm="std",
            Min_mm="min",
            Max_mm="max",
        )
        .sort_values("Year")
    )
    annual["Year"] = annual["Year"].astype(int)
    return annual


def compute_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly rainfall totals and averages across the selection."""
    valid = df.dropna(subset=["Month", "Rainfall_mm"]).copy()
    if valid.empty:
        return pd.DataFrame(
            columns=["Month", "Month_Name", "Total_mm", "Mean_mm", "Std_Dev_mm", "Min_mm", "Max_mm", "Observations"]
        )
    monthly = (
        valid.groupby("Month", as_index=False)["Rainfall_mm"]
        .agg(
            Total_mm="sum",
            Mean_mm="mean",
            Std_Dev_mm="std",
            Min_mm="min",
            Max_mm="max",
            Observations="count",
        )
        .sort_values("Month")
    )
    monthly["Month"] = monthly["Month"].astype(int)
    monthly["Month_Name"] = monthly["Month"].apply(lambda m: calendar.month_abbr[m])
    return monthly


def compute_seasonal_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute seasonal rainfall distribution (Winter, Pre-Monsoon, Monsoon, Post-Monsoon)."""
    sdf = add_season_column(df).dropna(subset=["Season", "Rainfall_mm"])
    if sdf.empty:
        return pd.DataFrame(columns=["Season", "Total_mm", "Mean_mm", "Std_Dev_mm", "Min_mm", "Max_mm", "Observations"])
    agg = (
        sdf.groupby("Season", as_index=False)["Rainfall_mm"]
        .agg(
            Total_mm="sum",
            Mean_mm="mean",
            Std_Dev_mm="std",
            Min_mm="min",
            Max_mm="max",
            Observations="count",
        )
    )
    agg["Season"] = pd.Categorical(agg["Season"], categories=SEASON_ORDER, ordered=True)
    return agg.sort_values("Season").reset_index(drop=True)


def compute_anomalies(years: np.ndarray, values: np.ndarray) -> pd.DataFrame:
    """Compute baseline mean, absolute anomaly (mm), and standardized z-score anomaly."""
    if len(values) == 0:
        return pd.DataFrame(columns=["Year", "Value_mm", "Baseline_Mean_mm", "Anomaly_mm", "Z_Score"])
    mean_val = float(np.mean(values))
    std_val = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    anom = values - mean_val
    z_score = anom / std_val if std_val > 0 else np.zeros_like(anom)
    return pd.DataFrame(
        {
            "Year": years.astype(int),
            "Value_mm": np.round(values, 2),
            "Baseline_Mean_mm": round(mean_val, 2),
            "Anomaly_mm": np.round(anom, 2),
            "Z_Score": np.round(z_score, 3),
        }
    )


def mann_kendall_test(values: np.ndarray, alpha: float = 0.05) -> Dict[str, Any]:
    """
    Perform the two-sided Mann-Kendall non-parametric trend test with tie correction.
    Requires at least 4 observations for meaningful normal approximation.
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 4:
        return {
            "n": n,
            "S": None,
            "var_S": None,
            "Z": None,
            "p_value": None,
            "significant": False,
            "trend": "Insufficient data (need >= 4 observations)",
        }

    s = 0
    for k in range(n - 1):
        s += int(np.sum(np.sign(x[k + 1 :] - x[k])))

    # Tie correction for variance
    unique_x, counts = np.unique(x, return_counts=True)
    tie_sum = np.sum(counts * (counts - 1) * (2 * counts + 5))
    var_s = (n * (n - 1) * (2 * n + 5) - tie_sum) / 18.0

    if var_s <= 0:
        z = 0.0
    elif s > 0:
        z = (s - 1.0) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1.0) / np.sqrt(var_s)
    else:
        z = 0.0

    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    significant = p_value < alpha

    if significant and z > 0:
        trend = "Statistically significant increasing trend"
    elif significant and z < 0:
        trend = "Statistically significant decreasing trend"
    elif z > 0:
        trend = "No statistically significant trend (weakly positive)"
    elif z < 0:
        trend = "No statistically significant trend (weakly negative)"
    else:
        trend = "No trend"

    return {
        "n": n,
        "S": int(s),
        "var_S": round(float(var_s), 4),
        "Z": round(float(z), 4),
        "p_value": round(p_value, 6),
        "significant": significant,
        "trend": trend,
    }


def sens_slope(years: np.ndarray, values: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute Sen's non-parametric slope estimator (median of pairwise slopes)
    and corresponding intercept.
    """
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    mask = (~np.isnan(x)) & (~np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 2:
        return None, None

    slopes = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            if x[j] != x[i]:
                slopes.append((y[j] - y[i]) / (x[j] - x[i]))

    if not slopes:
        return None, None
    med_slope = float(np.median(slopes))
    intercept = float(np.median(y - med_slope * x))
    return round(med_slope, 4), round(intercept, 4)


def linear_trend(years: np.ndarray, values: np.ndarray) -> Dict[str, Any]:
    """Compute ordinary least-squares linear trend using scipy.stats.linregress."""
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    mask = (~np.isnan(x)) & (~np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 2:
        return {"slope": None, "intercept": None, "r_value": None, "r_squared": None, "p_value": None}
    res = stats.linregress(x, y)
    return {
        "slope": round(float(res.slope), 4),
        "intercept": round(float(res.intercept), 4),
        "r_value": round(float(res.rvalue), 4),
        "r_squared": round(float(res.rvalue ** 2), 4),
        "p_value": round(float(res.pvalue), 6),
    }

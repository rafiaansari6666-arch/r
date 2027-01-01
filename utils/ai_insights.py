"""
Local, Python-based analytical explanation engine ("AI Insights")
for Rainfall Intelligence – Lahore.

Generates clear, plain-English explanations strictly from the user's uploaded
rainfall dataset and calculated statistical/ML results. No external paid AI
API key is required.
"""

from __future__ import annotations

import calendar
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.rainfall_statistics import (
    compute_annual_station_totals,
    compute_monthly_summary,
    compute_seasonal_summary,
    linear_trend,
    mann_kendall_test,
    sens_slope,
)


def generate_ai_insights(
    df: pd.DataFrame,
    forecast_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build structured analytical explanations strictly from uploaded data."""
    if df is None or df.empty:
        return {"ready": False, "sections": []}

    valid = df.dropna(subset=["Rainfall_mm"]).copy()
    if valid.empty:
        return {"ready": False, "sections": []}

    sections: List[Dict[str, str]] = []
    annual_df = compute_annual_station_totals(valid)
    has_monthly = bool(valid["Month"].dropna().any())

    # 1. Overview & Rainfall Trends
    if len(annual_df) >= 2:
        yrs = annual_df["Year"].to_numpy(dtype=float)
        vals = annual_df["Mean_Annual_Total_mm"].to_numpy(dtype=float)
        lin = linear_trend(yrs, vals)
        mk = mann_kendall_test(vals)
        s_slope, _ = sens_slope(yrs, vals)
        yr_span = f"{int(yrs.min())}–{int(yrs.max())}"

        if mk["p_value"] is not None:
            sig_word = "statistically significant" if mk["significant"] else "not statistically significant"
            trend_text = (
                f"Across **{yr_span}** ({len(annual_df)} years), the average annual station rainfall total "
                f"is **{np.mean(vals):,.1f} mm/year**. The ordinary least-squares linear trend is "
                f"**{lin['slope']:+.2f} mm/year** (R² = {lin['r_squared']:.3f}), and the non-parametric "
                f"Sen's slope is **{s_slope:+.2f} mm/year**. The Mann-Kendall test gives "
                f"Z = **{mk['Z']:+.3f}** (p = **{mk['p_value']:.4f}**), indicating that this trend is "
                f"**{sig_word}** at α = 0.05."
            )
        else:
            trend_text = (
                f"Across **{yr_span}** ({len(annual_df)} years), the average annual station rainfall total "
                f"is **{np.mean(vals):,.1f} mm/year** with a linear slope of **{lin['slope']:+.2f} mm/year**. "
                f"At least 4 years of data are needed to test statistical significance with Mann-Kendall."
            )
        sections.append({"title": "Rainfall Trend Summary", "body": trend_text})

    # 2. Highest & Lowest Periods
    if not annual_df.empty:
        wettest_yr = annual_df.loc[annual_df["Mean_Annual_Total_mm"].idxmax()]
        driest_yr = annual_df.loc[annual_df["Mean_Annual_Total_mm"].idxmin()]
        period_text = (
            f"- **Wettest year:** **{int(wettest_yr['Year'])}** with a mean station total of "
            f"**{wettest_yr['Mean_Annual_Total_mm']:,.1f} mm**.\n"
            f"- **Driest year:** **{int(driest_yr['Year'])}** with a mean station total of "
            f"**{driest_yr['Mean_Annual_Total_mm']:,.1f} mm**."
        )
        if has_monthly:
            monthly_df = compute_monthly_summary(valid)
            if not monthly_df.empty:
                wet_m = monthly_df.loc[monthly_df["Mean_mm"].idxmax()]
                dry_m = monthly_df.loc[monthly_df["Mean_mm"].idxmin()]
                period_text += (
                    f"\n- **Wettest month (average):** **{wet_m['Month_Name']}** "
                    f"(**{wet_m['Mean_mm']:,.1f} mm/month**)."
                    f"\n- **Driest month (average):** **{dry_m['Month_Name']}** "
                    f"(**{dry_m['Mean_mm']:,.1f} mm/month**)."
                )
            seasonal_df = compute_seasonal_summary(valid)
            if not seasonal_df.empty:
                total_all = seasonal_df["Total_mm"].sum()
                monsoon_row = seasonal_df[seasonal_df["Season"].astype(str).str.contains(r"Monsoon \(JJAS\)")]
                if not monsoon_row.empty and total_all > 0:
                    share = float(monsoon_row["Total_mm"].iloc[0] / total_all * 100.0)
                    period_text += (
                        f"\n- **Monsoon (JJAS) contribution:** **{share:.1f}%** of total recorded rainfall."
                    )
        sections.append({"title": "Highest & Lowest Rainfall Periods", "body": period_text})

    # 3. Station Comparisons
    st_agg = (
        valid.groupby("Station_Name", as_index=False)["Rainfall_mm"]
        .agg(Total="sum", Mean="mean", Max="max", Obs="count")
        .sort_values("Mean", ascending=False)
    )
    if len(st_agg) >= 2:
        top_st = st_agg.iloc[0]
        low_st = st_agg.iloc[-1]
        st_text = (
            f"Among **{len(st_agg)} stations**, **{top_st['Station_Name']}** recorded the highest average "
            f"observation (**{top_st['Mean']:,.1f} mm**, peak **{top_st['Max']:,.1f} mm** across {int(top_st['Obs'])} records), "
            f"while **{low_st['Station_Name']}** recorded the lowest average (**{low_st['Mean']:,.1f} mm**, "
            f"across {int(low_st['Obs'])} records)."
        )
        sections.append({"title": "Station-Wise Comparison", "body": st_text})

    # 4. Unusual / Extreme Rainfall Observations
    non_neg = valid[valid["Rainfall_mm"] >= 0]["Rainfall_mm"]
    if len(non_neg) >= 8:
        q1, q3 = float(non_neg.quantile(0.25)), float(non_neg.quantile(0.75))
        iqr = q3 - q1
        fence = max(q3 + 3.0 * iqr, 300.0 if has_monthly else 1800.0)
        extremes = valid[valid["Rainfall_mm"] > fence].sort_values("Rainfall_mm", ascending=False)
        if not extremes.empty:
            top_row = extremes.iloc[0]
            m_lbl = f" {calendar.month_abbr[int(top_row['Month'])]}" if pd.notna(top_row["Month"]) else ""
            y_lbl = f" {int(top_row['Year'])}" if pd.notna(top_row["Year"]) else ""
            ex_text = (
                f"Detected **{len(extremes)} extreme observation(s)** above the statistical review threshold "
                f"of **{fence:,.1f} mm** (IQR fence). The single highest recorded value is "
                f"**{top_row['Rainfall_mm']:,.1f} mm** at **{top_row['Station_Name']}**{m_lbl}{y_lbl}. "
                "Please double-check whether extreme entries reflect intense storm events or unit/entry errors."
            )
        else:
            ex_text = (
                f"No observations exceeded the extreme review threshold of **{fence:,.1f} mm**. "
                f"The maximum single recorded value is **{float(non_neg.max()):,.1f} mm**."
            )
        sections.append({"title": "Unusual & Extreme Observations", "body": ex_text})

    # 5. Possible Urban Flooding Implications (qualitative, non-hydraulic)
    max_val = float(valid["Rainfall_mm"].max())
    heavy_threshold = 150.0 if has_monthly else 900.0
    heavy_count = int((valid["Rainfall_mm"] >= heavy_threshold).sum())
    flood_text = (
        f"Your dataset contains **{heavy_count}** observation(s) at or above **{heavy_threshold:,.0f} mm** "
        f"(peak: **{max_val:,.1f} mm**). In densely urbanized areas like Lahore with high impervious surface cover, "
        "concentrated monsoon rainfall can exceed local drainage capacity and lead to temporary waterlogging "
        "in low-lying neighborhoods and major road corridors. *Note: Actual flood inundation depth and extent "
        "require hydraulic drainage capacity, elevation (DEM), and land-use data not contained in rainfall-only files.*"
    )
    sections.append({"title": "Urban Flooding Implications (Qualitative)", "body": flood_text})

    # 6. Future Prediction Summary (if already run)
    if forecast_result and forecast_result.get("available"):
        best = forecast_result["best_model"]
        bm = forecast_result["metrics"][best]
        fdf = forecast_result["future_df"]
        col_name = f"{best} (mm)"
        avg_pred = float(fdf[col_name].mean()) if col_name in fdf.columns else 0.0
        pred_text = (
            f"For **{forecast_result['station']}**, the best chronological test model is **{best}** "
            f"(RMSE = **{bm['RMSE (mm)']} mm**, MAE = **{bm['MAE (mm)']} mm**, R² = **{bm['R²']}**). "
            f"Over the next **{len(fdf)} projected months**, the mean estimated monthly rainfall is "
            f"**{avg_pred:,.1f} mm/month**. Treat these strictly as historical-pattern projections, "
            "not operational weather forecasts."
        )
        sections.append({"title": "Forecast Model Interpretation", "body": pred_text})
    elif forecast_result and not forecast_result.get("available"):
        sections.append({"title": "Forecast Model Limitation", "body": str(forecast_result.get("reason", ""))})

    return {"ready": True, "sections": sections}


def answer_data_question(
    question: str,
    df: pd.DataFrame,
    forecast_result: Optional[Dict[str, Any]] = None,
) -> str:
    """Answer common user questions strictly from the uploaded dataset (no hallucination)."""
    if df is None or df.empty:
        return "No dataset is loaded yet. Please upload a rainfall Excel or CSV file first."

    q = question.strip().lower()
    valid = df.dropna(subset=["Rainfall_mm"]).copy()
    if valid.empty:
        return "The uploaded dataset has no valid numeric rainfall values."

    # Check if user mentions a specific 4-digit year
    import re
    years_in_q = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", q)]
    if years_in_q and ("average" in q or "mean" in q or "total" in q or "rain" in q):
        if len(years_in_q) == 1:
            yr = years_in_q[0]
            sub = valid[valid["Year"] == yr]
            if sub.empty:
                return f"No records were found for the year **{yr}** in your uploaded dataset."
            st_sum = sub.groupby("Station_Name")["Rainfall_mm"].sum()
            return (
                f"In **{yr}** (calculated from {len(sub)} records across {len(st_sum)} station(s)):\n"
                f"- Average annual station total: **{st_sum.mean():,.1f} mm**\n"
                f"- Average individual observation: **{sub['Rainfall_mm'].mean():,.2f} mm**\n"
                f"- Highest single observation: **{sub['Rainfall_mm'].max():,.1f} mm**"
            )
        elif len(years_in_q) >= 2:
            y1, y2 = years_in_q[0], years_in_q[1]
            s1 = valid[valid["Year"] == y1].groupby("Station_Name")["Rainfall_mm"].sum()
            s2 = valid[valid["Year"] == y2].groupby("Station_Name")["Rainfall_mm"].sum()
            if s1.empty or s2.empty:
                return f"One or both years ({y1}, {y2}) are missing from your uploaded dataset."
            diff = float(s2.mean() - s1.mean())
            return (
                f"Comparison between **{y1}** and **{y2}** (mean annual station totals):\n"
                f"- **{y1}:** {s1.mean():,.1f} mm ({len(s1)} station(s))\n"
                f"- **{y2}:** {s2.mean():,.1f} mm ({len(s2)} station(s))\n"
                f"- Difference ({y2} − {y1}): **{diff:+,.1f} mm**"
            )

    if "highest" in q and "station" in q:
        idx = valid["Rainfall_mm"].idxmax()
        row = valid.loc[idx]
        m_str = f" {calendar.month_abbr[int(row['Month'])]}" if pd.notna(row["Month"]) else ""
        y_str = f" {int(row['Year'])}" if pd.notna(row["Year"]) else ""
        return (
            f"The highest single rainfall observation was recorded at **{row['Station_Name']}**: "
            f"**{row['Rainfall_mm']:,.1f} mm**{m_str}{y_str}."
        )

    if "highest" in q and "month" in q:
        if not valid["Month"].notna().any():
            return "Monthly breakdown is unavailable because your dataset does not contain monthly observations."
        mdf = compute_monthly_summary(valid)
        wet = mdf.loc[mdf["Mean_mm"].idxmax()]
        return (
            f"The month with the highest average rainfall is **{wet['Month_Name']}** "
            f"(**{wet['Mean_mm']:,.1f} mm/month**, total recorded: **{wet['Total_mm']:,.1f} mm**)."
        )

    if "idw" in q or "spline" in q or "kriging" in q:
        return (
            "**Comparison of Spatial Interpolation Methods:**\n"
            "- **IDW (Inverse Distance Weighting):** Estimates unknown points using a weighted average of nearby stations; closer stations have more influence.\n"
            "- **Spline (Thin-Plate RBF):** Fits a smooth continuous surface passing near or through all stations; great for smooth gradients but can overshoot between sparse stations.\n"
            "- **Ordinary Kriging:** A geostatistical method that models spatial autocorrelation using a variogram and also produces a **prediction variance (uncertainty) map**."
        )

    if "trend" in q:
        insights = generate_ai_insights(df, forecast_result)
        for sec in insights["sections"]:
            if "Trend" in sec["title"]:
                return sec["body"]
        return "At least 2 years of rainfall data are needed to compute a trend."

    if "predict" in q or "forecast" in q or "future" in q:
        insights = generate_ai_insights(df, forecast_result)
        for sec in insights["sections"]:
            if "Forecast" in sec["title"]:
                return sec["body"]
        return "Please run the models on the **Rainfall Prediction** page first to evaluate forecasting accuracy."

    return (
        "Here are the types of questions I can answer from your uploaded dataset:\n"
        "- *What was the average rainfall in 2020?*\n"
        "- *Compare rainfall between 2015 and 2025.*\n"
        "- *Which station recorded the highest rainfall?*\n"
        "- *Which month had the highest rainfall?*\n"
        "- *Explain the rainfall trend.*\n"
        "- *Explain the difference between IDW, Spline and Kriging.*\n"
        "- *Explain the prediction results.*"
    )

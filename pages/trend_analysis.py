"""Rainfall Trend Analysis Page – Rainfall Intelligence – Lahore."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.rainfall_statistics import (
    compute_annual_station_totals,
    compute_anomalies,
    compute_monthly_summary,
    compute_seasonal_summary,
    linear_trend,
    mann_kendall_test,
    sens_slope,
)


def render() -> None:
    """Render the Rainfall Trend Analysis page."""
    st.markdown(
        """
        <div class="page-header">
            <h1>Rainfall Trend Analysis</h1>
            <p>Linear regression, Mann-Kendall trend test, Sen's slope estimator, and anomaly analysis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame | None = st.session_state.get("rainfall_df")
    if df is None or df.empty:
        st.info("No dataset loaded yet. Please upload a file on **Upload Rainfall Data**.")
        return

    meta: dict = st.session_state.get("dataset_meta", {})
    has_monthly = bool(meta.get("has_monthly_data") and df["Month"].dropna().any())
    stations = ["All Stations (Lahore Mean)"] + sorted(df["Station_Name"].dropna().unique().tolist())

    c1, c2 = st.columns([2, 1])
    with c1:
        selected_station = st.selectbox("Select Series", options=stations, key="trend_station")
    with c2:
        alpha = st.selectbox("Significance Level (alpha)", options=[0.01, 0.05, 0.10], index=1)

    sub = df if selected_station == "All Stations (Lahore Mean)" else df[df["Station_Name"] == selected_station]
    annual_df = compute_annual_station_totals(sub)

    if len(annual_df) < 2:
        st.warning(
            "At least 2 distinct years of rainfall observations are required for trend analysis. "
            f"Currently only {len(annual_df)} year(s) available for '{selected_station}'."
        )
        return

    years = annual_df["Year"].to_numpy(dtype=float)
    values = annual_df["Mean_Annual_Total_mm"].to_numpy(dtype=float)

    lin = linear_trend(years, values)
    mk = mann_kendall_test(values, alpha=alpha)
    s_slope, s_intercept = sens_slope(years, values)
    anom_df = compute_anomalies(years, values)

    # ------------------------------------------------------------------
    # Statistical Results Cards
    # ------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Linear Slope",
        f"{lin['slope']:+.2f} mm/yr" if lin["slope"] is not None else "N/A",
        f"R² = {lin['r_squared']:.3f}" if lin["r_squared"] is not None else "",
    )
    k2.metric(
        "Sen's Slope",
        f"{s_slope:+.2f} mm/yr" if s_slope is not None else "N/A",
        "Non-parametric median slope",
    )
    k3.metric(
        "Mann-Kendall Z",
        f"{mk['Z']:+.3f}" if mk["Z"] is not None else "N/A",
        f"S = {mk['S']}" if mk["S"] is not None else "",
    )
    k4.metric(
        "Mann-Kendall p-value",
        f"{mk['p_value']:.4f}" if mk["p_value"] is not None else "N/A",
        "Significant" if mk["significant"] else "Not significant",
    )

    # Interpretation banner
    if mk["p_value"] is None:
        st.info(
            f"**Interpretation ({selected_station}):** Only {mk['n']} years are available. "
            "The Mann-Kendall test requires at least 4 annual observations to evaluate statistical significance."
        )
    elif mk["significant"]:
        direction = "increasing" if mk["Z"] > 0 else "decreasing"
        st.success(
            f"**Statistical Interpretation:** There is a **statistically significant {direction} trend** "
            f"at α = {alpha} (Mann-Kendall Z = {mk['Z']:+.3f}, p = {mk['p_value']:.4f}; "
            f"Sen's slope = {s_slope:+.2f} mm/year)."
        )
    else:
        st.info(
            f"**Statistical Interpretation:** {mk['trend']} at α = {alpha} "
            f"(Mann-Kendall Z = {mk['Z']:+.3f}, p = {mk['p_value']:.4f}; "
            f"Sen's slope = {s_slope:+.2f} mm/year). Observed year-to-year variations cannot be "
            "distinguished from random climate variability at this sample size."
        )

    # ------------------------------------------------------------------
    # Trend & Sen's Slope Plot
    # ------------------------------------------------------------------
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=annual_df["Year"],
            y=values,
            mode="lines+markers",
            name="Annual Total (mm)",
            line=dict(color="#1D4ED8", width=2.5),
            marker=dict(size=8),
        )
    )
    if lin["slope"] is not None:
        fig.add_trace(
            go.Scatter(
                x=annual_df["Year"],
                y=lin["slope"] * years + lin["intercept"],
                mode="lines",
                name=f"Linear Trend ({lin['slope']:+.2f} mm/yr)",
                line=dict(color="#DC2626", width=2, dash="dash"),
            )
        )
    if s_slope is not None and s_intercept is not None:
        fig.add_trace(
            go.Scatter(
                x=annual_df["Year"],
                y=s_slope * years + s_intercept,
                mode="lines",
                name=f"Sen's Slope ({s_slope:+.2f} mm/yr)",
                line=dict(color="#059669", width=2, dash="dot"),
            )
        )
    fig.update_layout(
        title=f"Annual Rainfall Trend — {selected_station}",
        xaxis_title="Year",
        yaxis_title="Annual Rainfall (mm)",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(dtick=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    # Anomaly Table & Monthly/Seasonal Breakdown
    # ------------------------------------------------------------------
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Standardized Anomaly (Z-Score)")
        fig_z = go.Figure(
            go.Bar(
                x=anom_df["Year"],
                y=anom_df["Z_Score"],
                marker_color=["#1D4ED8" if z >= 0 else "#DC2626" for z in anom_df["Z_Score"]],
            )
        )
        fig_z.add_hline(y=0, line_color="#64748B")
        fig_z.update_layout(
            xaxis_title="Year",
            yaxis_title="Standardized Anomaly (σ)",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_z, use_container_width=True)

    with col_r:
        st.subheader("Seasonal & Monthly Comparison")
        if has_monthly:
            seas = compute_seasonal_summary(sub)
            st.dataframe(seas.round(2), use_container_width=True)
            mon = compute_monthly_summary(sub)
            st.dataframe(mon[["Month_Name", "Mean_mm", "Total_mm", "Max_mm"]].round(2), use_container_width=True, height=220)
        else:
            st.dataframe(anom_df, use_container_width=True)

    st.download_button(
        "Download Trend & Anomaly Table (CSV)",
        data=anom_df.to_csv(index=False).encode("utf-8"),
        file_name="lahore_rainfall_trend_anomalies.csv",
        mime="text/csv",
    )

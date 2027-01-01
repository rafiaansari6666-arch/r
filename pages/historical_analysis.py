"""Historical Rainfall Analysis Page – Rainfall Intelligence – Lahore."""

from __future__ import annotations

import calendar
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.rainfall_statistics import (
    SEASON_ORDER,
    add_season_column,
    compute_annual_station_totals,
    compute_anomalies,
    compute_monthly_summary,
    compute_seasonal_summary,
)


def render() -> None:
    """Render the Historical Rainfall Analysis page."""
    st.markdown(
        """
        <div class="page-header">
            <h1>Historical Rainfall Analysis</h1>
            <p>Annual totals, monthly averages, seasonal distribution, station comparison, and anomalies.</p>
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
    all_stations = sorted(df["Station_Name"].dropna().unique().tolist())
    all_years = sorted([int(y) for y in df["Year"].dropna().unique()])

    # ------------------------------------------------------------------
    # Interactive Filters (Year, Month, Station, Time Period, Season)
    # ------------------------------------------------------------------
    with st.expander("Analysis Filters", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            selected_stations = st.multiselect(
                "Select Stations",
                options=all_stations,
                default=all_stations,
                key="hist_stations",
            )
            if len(all_years) >= 2:
                year_range = st.slider(
                    "Select Time Period (Years)",
                    min_value=min(all_years),
                    max_value=max(all_years),
                    value=(min(all_years), max(all_years)),
                    key="hist_years",
                )
            elif len(all_years) == 1:
                year_range = (all_years[0], all_years[0])
                st.caption(f"Single year available: {all_years[0]}")
            else:
                year_range = None

        with c2:
            if has_monthly:
                avail_months = sorted([int(m) for m in df["Month"].dropna().unique()])
                selected_months = st.multiselect(
                    "Select Months",
                    options=avail_months,
                    default=avail_months,
                    format_func=lambda m: calendar.month_abbr[m],
                    key="hist_months",
                )
                selected_seasons = st.multiselect(
                    "Select Seasonal Period",
                    options=SEASON_ORDER,
                    default=SEASON_ORDER,
                    key="hist_seasons",
                )
            else:
                selected_months = []
                selected_seasons = []
                st.caption("Month and seasonal filters require monthly observations.")

    filtered = add_season_column(df)
    if selected_stations:
        filtered = filtered[filtered["Station_Name"].isin(selected_stations)]
    if year_range is not None:
        filtered = filtered[
            filtered["Year"].notna()
            & (filtered["Year"] >= year_range[0])
            & (filtered["Year"] <= year_range[1])
        ]
    if has_monthly and selected_months:
        filtered = filtered[filtered["Month"].isin(selected_months)]
    if has_monthly and selected_seasons:
        filtered = filtered[filtered["Season"].isin(selected_seasons)]

    valid = filtered["Rainfall_mm"].dropna()
    if valid.empty:
        st.warning("No valid rainfall observations match the current filter selection.")
        return

    # ------------------------------------------------------------------
    # Summary Metrics (distinguishing observation stats vs annual totals)
    # ------------------------------------------------------------------
    annual_df = compute_annual_station_totals(filtered)
    monthly_df = compute_monthly_summary(filtered) if has_monthly else pd.DataFrame()
    seasonal_df = compute_seasonal_summary(filtered) if has_monthly else pd.DataFrame()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Mean Annual Total", f"{annual_df['Mean_Annual_Total_mm'].mean():,.1f} mm" if not annual_df.empty else "N/A")
    m2.metric("Mean Observation", f"{valid.mean():,.2f} mm")
    m3.metric("Maximum", f"{valid.max():,.1f} mm")
    m4.metric("Minimum", f"{valid.min():,.1f} mm")
    m5.metric("Std. Deviation", f"{valid.std(ddof=1):,.2f} mm" if len(valid) > 1 else "0.00 mm")

    st.caption(
        "Note: **Mean Annual Total** averages annual station sums (mm/year), whereas "
        "**Mean Observation** averages individual records (monthly or annual depending on your file)."
    )

    # ------------------------------------------------------------------
    # Annual Totals vs Monthly Averages Charts
    # ------------------------------------------------------------------
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Annual Rainfall Totals (Mean Across Stations)")
        if not annual_df.empty:
            fig_ann = px.line(
                annual_df,
                x="Year",
                y="Mean_Annual_Total_mm",
                markers=True,
                labels={"Mean_Annual_Total_mm": "Mean Annual Total (mm)", "Year": "Year"},
            )
            fig_ann.update_traces(line=dict(color="#1D4ED8", width=2.5), marker=dict(size=7))
            fig_ann.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", xaxis=dict(dtick=1))
            st.plotly_chart(fig_ann, use_container_width=True)
        else:
            st.info("No annual totals available.")

    with col_b:
        st.subheader("Monthly Rainfall Averages & Totals")
        if not monthly_df.empty:
            fig_mon = go.Figure()
            fig_mon.add_trace(
                go.Bar(
                    x=monthly_df["Month_Name"],
                    y=monthly_df["Mean_mm"],
                    name="Monthly Average (mm)",
                    marker_color="#0284C7",
                )
            )
            fig_mon.update_layout(
                xaxis_title="Month",
                yaxis_title="Mean Monthly Rainfall (mm)",
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_mon, use_container_width=True)
        else:
            st.info("Monthly averages are unavailable for annual-only datasets.")

    # ------------------------------------------------------------------
    # Seasonal Distribution & Anomalies
    # ------------------------------------------------------------------
    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Seasonal Rainfall Distribution")
        if not seasonal_df.empty:
            fig_seas = px.bar(
                seasonal_df,
                x="Season",
                y="Total_mm",
                color="Mean_mm",
                color_continuous_scale="Blues",
                labels={"Total_mm": "Total Rainfall (mm)", "Mean_mm": "Mean (mm)"},
                text_auto=".1f",
            )
            fig_seas.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_seas, use_container_width=True)
        else:
            st.info("Seasonal distribution requires monthly data.")

    with col_d:
        st.subheader("Annual Rainfall Anomalies (mm)")
        if len(annual_df) >= 2:
            anom_df = compute_anomalies(
                annual_df["Year"].to_numpy(),
                annual_df["Mean_Annual_Total_mm"].to_numpy(),
            )
            colors = ["#1D4ED8" if v >= 0 else "#DC2626" for v in anom_df["Anomaly_mm"]]
            fig_anom = go.Figure(
                go.Bar(
                    x=anom_df["Year"],
                    y=anom_df["Anomaly_mm"],
                    marker_color=colors,
                    name="Anomaly (mm)",
                )
            )
            fig_anom.add_hline(y=0, line_dash="dash", line_color="#64748B")
            fig_anom.update_layout(
                xaxis_title="Year",
                yaxis_title="Departure from Period Mean (mm)",
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                xaxis=dict(dtick=1),
            )
            st.plotly_chart(fig_anom, use_container_width=True)
        else:
            anom_df = pd.DataFrame()
            st.info("At least 2 years are required to compute annual anomalies.")

    # ------------------------------------------------------------------
    # Station Comparison & CSV Downloads
    # ------------------------------------------------------------------
    st.subheader("Station-Wise Statistical Summary")
    station_stats = (
        filtered.dropna(subset=["Station_Name", "Rainfall_mm"])
        .groupby("Station_Name", as_index=False)["Rainfall_mm"]
        .agg(
            Observations="count",
            Total_mm="sum",
            Mean_mm="mean",
            Std_Dev_mm="std",
            Min_mm="min",
            Max_mm="max",
        )
        .round(2)
    )
    st.dataframe(station_stats, use_container_width=True)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Download Annual Totals (CSV)",
            data=annual_df.to_csv(index=False).encode("utf-8"),
            file_name="lahore_annual_rainfall_totals.csv",
            mime="text/csv",
        )
    with dl2:
        if not monthly_df.empty:
            st.download_button(
                "Download Monthly Summary (CSV)",
                data=monthly_df.to_csv(index=False).encode("utf-8"),
                file_name="lahore_monthly_rainfall_summary.csv",
                mime="text/csv",
            )
    with dl3:
        st.download_button(
            "Download Station Summary (CSV)",
            data=station_stats.to_csv(index=False).encode("utf-8"),
            file_name="lahore_station_rainfall_summary.csv",
            mime="text/csv",
        )

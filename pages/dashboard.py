"""
Dashboard Page – Rainfall Intelligence – Lahore
Displays KPIs, interactive filters, and five interactive Plotly charts
computed strictly from the uploaded dataset.
"""

from __future__ import annotations

import calendar
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def _kpi_card(label: str, value: str, sub: str = "") -> str:
    """Return HTML for a styled scientific KPI card."""
    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"{sub_html}"
        f"</div>"
    )


def render() -> None:
    """Render the main Dashboard page."""
    st.markdown(
        """
        <div class="page-header">
            <h1>Rainfall Intelligence – Lahore</h1>
            <p>Scientific Climate Analytics, Spatial Interpolation &amp; Forecasting Platform</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame | None = st.session_state.get("rainfall_df")
    meta: dict = st.session_state.get("dataset_meta", {})

    if df is None or df.empty:
        st.info(
            "No rainfall dataset is currently loaded. Upload a single Excel (`.xlsx`, `.xls`) "
            "or CSV (`.csv`) file on the **Upload Rainfall Data** page to populate this dashboard."
        )
        col1, col2 = st.columns([1, 3])
        with col1:
            if st.button("Go to Upload Rainfall Data", type="primary", use_container_width=True):
                st.session_state["current_page"] = "Upload Rainfall Data"
                st.rerun()

        st.markdown("### Supported Single-File Formats")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                "**Format A: Long Format**\n\n"
                "`Station_Name | Longitude | Latitude | Date | Rainfall_mm`"
            )
        with c2:
            st.markdown(
                "**Format B: Annual Format**\n\n"
                "`Station_Name | Longitude | Latitude | Year | Rainfall_mm`"
            )
        with c3:
            st.markdown(
                "**Format C: Wide Format**\n\n"
                "`Station_Name | Longitude | Latitude | 2015 | 2016 | ... | 2025`"
            )
        st.caption(
            "Note: Coordinates (Longitude, Latitude) are optional. "
            "No separate shapefile, DEM, or station file is required."
        )
        return

    # ------------------------------------------------------------------
    # Interactive Filters (Year, Month, Station)
    # ------------------------------------------------------------------
    has_monthly = bool(meta.get("has_monthly_data") and df["Month"].dropna().any())
    all_stations = sorted(df["Station_Name"].dropna().unique().tolist())
    all_years = sorted([int(y) for y in df["Year"].dropna().unique()])

    with st.expander("Dashboard Filters", expanded=True):
        f_col1, f_col2, f_col3 = st.columns([2, 2, 2])
        with f_col1:
            selected_stations = st.multiselect(
                "Filter by Station",
                options=all_stations,
                default=all_stations,
            )
        with f_col2:
            if len(all_years) >= 2:
                year_range = st.slider(
                    "Filter by Year Range",
                    min_value=min(all_years),
                    max_value=max(all_years),
                    value=(min(all_years), max(all_years)),
                )
            elif len(all_years) == 1:
                st.info(f"Single year in dataset: {all_years[0]}")
                year_range = (all_years[0], all_years[0])
            else:
                year_range = None
        with f_col3:
            if has_monthly:
                avail_months = sorted([int(m) for m in df["Month"].dropna().unique()])
                selected_months = st.multiselect(
                    "Filter by Month",
                    options=avail_months,
                    default=avail_months,
                    format_func=lambda m: calendar.month_abbr[m],
                )
            else:
                selected_months = []
                st.caption("Month filter unavailable (annual-level dataset).")

    # Apply filters
    filtered = df.copy()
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

    valid_rain = filtered["Rainfall_mm"].dropna()
    if valid_rain.empty:
        st.warning("No valid rainfall observations match the current filter selection.")
        return

    # ------------------------------------------------------------------
    # KPI Summary Cards (Section 6 requirements)
    # ------------------------------------------------------------------
    total_obs = int(len(valid_rain))
    max_rain = float(valid_rain.max())
    min_rain = float(valid_rain.min())
    num_stations = int(filtered["Station_Name"].dropna().nunique())
    num_years = int(filtered["Year"].dropna().nunique())

    # Average annual rainfall: sum per Station & Year, then average across station-years
    station_year_totals = (
        filtered.dropna(subset=["Year", "Rainfall_mm"])
        .groupby(["Station_Name", "Year"], as_index=False)["Rainfall_mm"]
        .sum()
    )
    avg_annual_rain = (
        float(station_year_totals["Rainfall_mm"].mean())
        if not station_year_totals.empty
        else float(valid_rain.mean())
    )

    if filtered["Year"].notna().any():
        yr_min = int(filtered["Year"].dropna().min())
        yr_max = int(filtered["Year"].dropna().max())
        study_period_str = f"{yr_min}–{yr_max}" if yr_min != yr_max else str(yr_min)
        study_period_sub = f"{num_years} year(s) selected"
    else:
        study_period_str = "N/A"
        study_period_sub = "No year values"

    row1 = st.columns(3)
    with row1[0]:
        st.markdown(
            _kpi_card("Rainfall Stations", f"{num_stations:,}", "Unique stations in selection"),
            unsafe_allow_html=True,
        )
    with row1[1]:
        st.markdown(
            _kpi_card("Total Observations", f"{total_obs:,}", f"Sum: {float(valid_rain.sum()):,.1f} mm"),
            unsafe_allow_html=True,
        )
    with row1[2]:
        st.markdown(
            _kpi_card("Average Annual Rainfall", f"{avg_annual_rain:,.1f} mm", "Mean station-year total"),
            unsafe_allow_html=True,
        )

    row2 = st.columns(3)
    with row2[0]:
        st.markdown(
            _kpi_card("Maximum Recorded", f"{max_rain:,.1f} mm", "Highest single observation"),
            unsafe_allow_html=True,
        )
    with row2[1]:
        st.markdown(
            _kpi_card("Minimum Recorded", f"{min_rain:,.1f} mm", "Lowest single observation"),
            unsafe_allow_html=True,
        )
    with row2[2]:
        st.markdown(
            _kpi_card("Selected Study Period", study_period_str, study_period_sub),
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ------------------------------------------------------------------
    # Interactive Charts
    # ------------------------------------------------------------------
    # Aggregate annual totals (mean across stations if multiple stations per year, or sum)
    annual_df = (
        filtered.dropna(subset=["Year", "Rainfall_mm"])
        .groupby("Year", as_index=False)["Rainfall_mm"]
        .agg(Total_Rainfall="sum", Mean_Rainfall="mean", Observations="count")
        .sort_values("Year")
    )
    annual_df["Year"] = annual_df["Year"].astype(int)

    c_left, c_right = st.columns(2)

    # 1. Annual Rainfall Chart
    with c_left:
        st.subheader("Annual Rainfall")
        y_col = "Mean_Rainfall" if num_stations > 1 else "Total_Rainfall"
        y_title = "Mean Station Rainfall (mm)" if num_stations > 1 else "Total Rainfall (mm)"
        fig_annual = px.bar(
            annual_df,
            x="Year",
            y=y_col,
            labels={"Year": "Year", y_col: y_title},
            color=y_col,
            color_continuous_scale="Blues",
            text_auto=".1f",
        )
        fig_annual.update_layout(
            coloraxis_showscale=False,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_annual, use_container_width=True)

    # 2. Monthly Rainfall Chart
    with c_right:
        st.subheader("Monthly Rainfall")
        if has_monthly and filtered["Month"].notna().any():
            monthly_df = (
                filtered.dropna(subset=["Month", "Rainfall_mm"])
                .groupby("Month", as_index=False)["Rainfall_mm"]
                .mean()
                .sort_values("Month")
            )
            monthly_df["Month_Name"] = monthly_df["Month"].astype(int).apply(
                lambda m: calendar.month_abbr[m]
            )
            fig_monthly = px.bar(
                monthly_df,
                x="Month_Name",
                y="Rainfall_mm",
                labels={"Month_Name": "Month", "Rainfall_mm": "Mean Rainfall (mm)"},
                color_discrete_sequence=["#0284C7"],
                text_auto=".1f",
            )
            fig_monthly.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_monthly, use_container_width=True)
        else:
            st.info(
                "Monthly rainfall breakdown is not available because the uploaded dataset "
                "contains annual-only observations."
            )

    c_left2, c_right2 = st.columns(2)

    # 3. Station-wise Rainfall Comparison
    with c_left2:
        st.subheader("Station-wise Rainfall Comparison")
        station_df = (
            filtered.dropna(subset=["Station_Name", "Rainfall_mm"])
            .groupby("Station_Name", as_index=False)["Rainfall_mm"]
            .agg(Total="sum", Mean="mean", Max="max")
            .sort_values("Mean", ascending=True)
        )
        fig_station = px.bar(
            station_df,
            x="Mean",
            y="Station_Name",
            orientation="h",
            labels={"Mean": "Mean Rainfall (mm)", "Station_Name": "Station"},
            color="Mean",
            color_continuous_scale="Blues",
            hover_data={"Total": ":.1f", "Max": ":.1f"},
        )
        fig_station.update_layout(
            coloraxis_showscale=False,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_station, use_container_width=True)

    # 4. Rainfall Distribution Chart
    with c_right2:
        st.subheader("Rainfall Distribution")
        fig_dist = px.histogram(
            filtered.dropna(subset=["Rainfall_mm"]),
            x="Rainfall_mm",
            nbins=25,
            marginal="box",
            labels={"Rainfall_mm": "Rainfall (mm)"},
            color_discrete_sequence=["#1D4ED8"],
        )
        fig_dist.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=20, b=20),
            yaxis_title="Frequency",
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    # ------------------------------------------------------------------
    # Station Distribution Map & Seasonal Rainfall Comparison
    # ------------------------------------------------------------------
    map_col, season_col = st.columns(2)

    with map_col:
        st.subheader("Rainfall Station Distribution Map")
        coord_df = filtered.dropna(subset=["Longitude", "Latitude", "Rainfall_mm"])
        if not coord_df.empty:
            station_geo = (
                coord_df.groupby("Station_Name", as_index=False)
                .agg(
                    Longitude=("Longitude", "mean"),
                    Latitude=("Latitude", "mean"),
                    Mean_Rainfall=("Rainfall_mm", "mean"),
                    Total_Rainfall=("Rainfall_mm", "sum"),
                    Observations=("Rainfall_mm", "count"),
                )
            )
            fig_map = px.scatter_map(
                station_geo,
                lat="Latitude",
                lon="Longitude",
                size="Mean_Rainfall",
                color="Mean_Rainfall",
                hover_name="Station_Name",
                hover_data={"Total_Rainfall": ":.1f", "Observations": True, "Latitude": ":.4f", "Longitude": ":.4f"},
                color_continuous_scale="Blues",
                zoom=9.5,
                height=380,
                map_style="open-street-map",
            )
            fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info(
                "Station distribution map is unavailable because the uploaded dataset "
                "does not contain Longitude/Latitude coordinates."
            )

    with season_col:
        st.subheader("Seasonal Rainfall Comparison")
        if has_monthly and filtered["Month"].notna().any():
            season_map = {
                12: "Winter (DJF)", 1: "Winter (DJF)", 2: "Winter (DJF)",
                3: "Pre-Monsoon (MAM)", 4: "Pre-Monsoon (MAM)", 5: "Pre-Monsoon (MAM)",
                6: "Monsoon (JJAS)", 7: "Monsoon (JJAS)", 8: "Monsoon (JJAS)", 9: "Monsoon (JJAS)",
                10: "Post-Monsoon (ON)", 11: "Post-Monsoon (ON)",
            }
            season_order = ["Winter (DJF)", "Pre-Monsoon (MAM)", "Monsoon (JJAS)", "Post-Monsoon (ON)"]
            sdf = filtered.dropna(subset=["Month", "Rainfall_mm"]).copy()
            sdf["Season"] = sdf["Month"].astype(int).map(season_map)
            season_agg = (
                sdf.groupby("Season", as_index=False)["Rainfall_mm"]
                .agg(Mean_Rainfall="mean", Total_Rainfall="sum")
            )
            season_agg["Season"] = pd.Categorical(season_agg["Season"], categories=season_order, ordered=True)
            season_agg = season_agg.sort_values("Season")
            fig_season = px.bar(
                season_agg,
                x="Season",
                y="Total_Rainfall",
                color="Total_Rainfall",
                color_continuous_scale="Blues",
                labels={"Total_Rainfall": "Total Rainfall (mm)", "Season": "Season"},
                text_auto=".1f",
                height=380,
            )
            fig_season.update_layout(
                coloraxis_showscale=False,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_season, use_container_width=True)
        else:
            st.info(
                "Seasonal comparison requires monthly data (`Date` or monthly columns). "
                "Upload monthly observations to view Winter, Pre-Monsoon, Monsoon, and Post-Monsoon totals."
            )

    # 5. Historical Rainfall Summary & Trend Overview
    st.subheader("Historical Rainfall Summary")
    summary_table = (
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
    st.dataframe(summary_table, use_container_width=True)

    st.subheader("Rainfall Trend Overview")
    if len(annual_df) >= 2:
        y_series = annual_df[y_col].to_numpy(dtype=float)
        x_series = annual_df["Year"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x_series, y_series, 1)
        trend_line = slope * x_series + intercept

        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=annual_df["Year"],
                y=annual_df[y_col],
                mode="lines+markers",
                name="Observed",
                line=dict(color="#1D4ED8", width=2.5),
                marker=dict(size=7),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=annual_df["Year"],
                y=trend_line,
                mode="lines",
                name=f"Linear Fit ({slope:+.2f} mm/yr)",
                line=dict(color="#DC2626", width=2, dash="dash"),
            )
        )
        fig_trend.update_layout(
            xaxis_title="Year",
            yaxis_title=y_title,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(dtick=1),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.info("At least 2 years of data are required to plot an annual rainfall trend line.")

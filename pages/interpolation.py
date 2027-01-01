"""Spatial Interpolation & Permanent GIS Mapping Page – Rainfall Intelligence – Lahore."""

from __future__ import annotations

import calendar
import folium
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from utils.interpolation_methods import (
    ALL_METHODS,
    METHOD_IDW,
    METHOD_KRIGING,
    METHOD_SPLINE,
    export_geotiff_bytes,
    grid_to_rgba_array,
    prepare_station_points,
    render_map_png_bytes,
    run_interpolation,
)


def _add_legend_html(min_v: float, mean_v: float, max_v: float, title: str, palette: str = "blues") -> str:
    if palette == "variance":
        grad = "linear-gradient(to right, rgb(254,240,138), rgb(249,115,22), rgb(185,28,28))"
    else:
        grad = "linear-gradient(to right, rgb(224,242,254), rgb(126,160,214), rgb(29,77,174))"
    return (
        f"<div style='background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:10px 14px;margin-top:8px;'>"
        f"<div style='font-size:0.8rem;font-weight:700;color:#1e293b;margin-bottom:5px;'>{title}</div>"
        f"<div style='height:14px;border-radius:4px;background:{grad};border:1px solid #94a3b8;'></div>"
        f"<div style='display:flex;justify-content:space-between;font-size:0.78rem;color:#334155;margin-top:4px;'>"
        f"<span>{min_v:,.2f}</span><span>{mean_v:,.2f}</span><span>{max_v:,.2f}</span>"
        f"</div></div>"
    )


def _add_permanent_gis_layers(fmap: folium.Map, geojson_layers: dict, tanks_df: pd.DataFrame) -> None:
    """Attach permanently bundled Lahore GIS vector layers and tanks with LayerControl toggles."""
    style_specs = [
        ("lahore_district", "Lahore District Boundary", {"color": "#1E3A8A", "weight": 2.4, "fillOpacity": 0.03, "dashArray": "6,4"}, True),
        ("river_ravi", "River Ravi", {"color": "#0284C7", "weight": 1.6, "fillColor": "#38BDF8", "fillOpacity": 0.45}, True),
        ("primary_drain", "Primary Drainage Network", {"color": "#0D9488", "weight": 2.5}, True),
        ("secondary_drain", "Secondary Drainage Network", {"color": "#14B8A6", "weight": 1.2, "opacity": 0.75}, False),
        ("primary_roads", "Primary Road Network", {"color": "#64748B", "weight": 1.2, "opacity": 0.75}, False),
        ("wasa_towns", "WASA Towns", {"color": "#475569", "weight": 1.1, "fillOpacity": 0.02}, False),
        ("study_area", "WASA Study Area", {"color": "#0F766E", "weight": 2.0, "fillOpacity": 0.03}, False),
    ]
    for key, label, style, show_default in style_specs:
        gj = geojson_layers.get(key)
        if gj:
            fg = folium.FeatureGroup(name=label, show=show_default)
            folium.GeoJson(gj, style_function=lambda _feat, s=style: s).add_to(fg)
            fg.add_to(fmap)

    if tanks_df is not None and not tanks_df.empty:
        tank_fg = folium.FeatureGroup(name="Underground Storage Tanks", show=True)
        for _, t in tanks_df.iterrows():
            cap_str = f"{t['Capacity']}" if pd.notna(t.get("Capacity")) else "N/A"
            folium.CircleMarker(
                location=[float(t["Latitude"]), float(t["Longitude"])],
                radius=6,
                color="#065F46",
                fill=True,
                fill_color="#10B981",
                fill_opacity=0.95,
                popup=folium.Popup(
                    f"<b>{t['Tank_Name']}</b> ({t['Tank_ID']})<br/>"
                    f"Capacity: <b>{cap_str}</b><br/>"
                    f"Lat: {t['Latitude']:.5f}, Lon: {t['Longitude']:.5f}",
                    max_width=240,
                ),
                tooltip=f"Tank: {t['Tank_Name']} (Cap: {cap_str})",
            ).add_to(tank_fg)
        tank_fg.add_to(fmap)


def render() -> None:
    """Render the Spatial Interpolation & Permanent GIS Mapping page."""
    st.markdown(
        """
        <div class="page-header">
            <h1>Spatial Interpolation &amp; GIS Mapping</h1>
            <p>Combines uploaded rainfall data with permanent Lahore boundary, drainage, roads &amp; storage tank layers (EPSG:32643).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gis_layers = st.session_state.get("gis_layers", {})
    geojson_layers = gis_layers.get("geojson", {})
    utm_layers = gis_layers.get("utm", {})
    tanks_df: pd.DataFrame = st.session_state.get("permanent_tanks", pd.DataFrame())
    boundary_utm = utm_layers.get("lahore_district")

    df: pd.DataFrame | None = st.session_state.get("rainfall_df")

    # Even before rainfall data is uploaded, let users view the permanent Lahore GIS layers!
    if df is None or df.empty:
        st.info(
            "Permanent GIS layers are loaded below. Upload rainfall Excel/CSV file(s) on "
            "**Upload Rainfall Data** to run IDW, Spline, and Ordinary Kriging overlays."
        )
        base_map = folium.Map(location=[31.54, 74.34], zoom_start=11, tiles="OpenStreetMap", control_scale=True)
        _add_permanent_gis_layers(base_map, geojson_layers, tanks_df)
        folium.LayerControl(collapsed=False).add_to(base_map)
        st_folium(base_map, height=500, use_container_width=True, returned_objects=[])
        return

    meta: dict = st.session_state.get("dataset_meta", {})
    if df["Latitude"].dropna().empty or df["Longitude"].dropna().empty:
        st.warning(
            "No matching station coordinates were found in your uploaded rainfall file or "
            "the permanent station lookup. Displaying permanent GIS layers only."
        )
        base_map = folium.Map(location=[31.54, 74.34], zoom_start=11, tiles="OpenStreetMap", control_scale=True)
        _add_permanent_gis_layers(base_map, geojson_layers, tanks_df)
        folium.LayerControl(collapsed=False).add_to(base_map)
        st_folium(base_map, height=480, use_container_width=True, returned_objects=[])
        return

    has_monthly = bool(meta.get("has_monthly_data") and df["Month"].dropna().any())
    years = sorted([int(y) for y in df["Year"].dropna().unique()])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        year_opts = ["All Years"] + years
        yr_choice = st.selectbox("Select Year", options=year_opts, index=len(year_opts) - 1)
        sel_year = None if yr_choice == "All Years" else int(yr_choice)
    with c2:
        if has_monthly:
            m_opts = ["All Months"] + sorted([int(m) for m in df["Month"].dropna().unique()])
            m_choice = st.selectbox(
                "Select Month",
                options=m_opts,
                format_func=lambda v: v if isinstance(v, str) else calendar.month_name[v],
            )
            sel_month = None if m_choice == "All Months" else int(m_choice)
        else:
            sel_month = None
            st.caption("Annual dataset (no month filter).")
    with c3:
        method = st.selectbox("Interpolation Method", options=ALL_METHODS, index=0)
    with c4:
        clip_to_lahore = st.checkbox("Clip to Lahore Boundary", value=(boundary_utm is not None), disabled=(boundary_utm is None))

    idw_power = 2.0
    idw_neighbors = None
    spline_smooth = 0.0
    kriging_model = "spherical"

    p1, p2 = st.columns(2)
    if method == METHOD_IDW:
        with p1:
            idw_power = st.slider("IDW Power Parameter", min_value=1.0, max_value=5.0, value=2.0, step=0.5)
        with p2:
            if st.checkbox("Limit Neighboring Stations", value=False):
                idw_neighbors = st.slider("Number of Neighbors", min_value=3, max_value=15, value=6)
    elif method == METHOD_SPLINE:
        with p1:
            spline_smooth = st.slider("Spline Smoothing Factor", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
    elif method == METHOD_KRIGING:
        with p1:
            kriging_model = st.selectbox("Variogram Model", options=["spherical", "exponential", "gaussian"])

    station_pts = prepare_station_points(df, year=sel_year, month=sel_month)
    if len(station_pts) < 3:
        st.error(f"At least **3 stations with distinct valid coordinates** are required (found {len(station_pts)}).")
        return

    with st.spinner(f"Running {method} interpolation in EPSG:32643..."):
        res = run_interpolation(
            df,
            year=sel_year,
            month=sel_month,
            method=method,
            idw_power=idw_power,
            idw_neighbors=idw_neighbors,
            spline_smoothing=spline_smooth,
            kriging_model=kriging_model,
            grid_size=70,
            clip_gdf_utm=boundary_utm if clip_to_lahore else None,
        )

    if not res.get("ok"):
        st.error(res.get("error", "Interpolation failed."))
        return

    st.session_state["last_interpolation"] = res

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Stations Used", f"{len(res['stations'])}")
    k2.metric("Min Interpolated (mm)", f"{res['min_mm']:,.2f}")
    k3.metric("Mean Interpolated (mm)", f"{res['mean_mm']:,.2f}")
    k4.metric("Max Interpolated (mm)", f"{res['max_mm']:,.2f}")

    period_label = f"{yr_choice}" + (f" ({calendar.month_abbr[sel_month]})" if sel_month else "")
    st.subheader(f"{method} Rainfall & Permanent GIS Map — {period_label}")

    fmap = folium.Map(location=[31.54, 74.34], zoom_start=11, tiles="OpenStreetMap", control_scale=True)

    # Interpolated rainfall raster overlay
    rgba = grid_to_rgba_array(res["grid"], res["min_mm"], res["max_mm"], palette="blues", alpha_val=190)
    folium.raster_layers.ImageOverlay(
        image=rgba,
        bounds=res["bounds_wgs84"],
        name=f"{method} Rainfall Surface (mm)",
        opacity=0.78,
        interactive=False,
    ).add_to(fmap)

    if res.get("variance_grid") is not None:
        vg = res["variance_grid"]
        v_rgba = grid_to_rgba_array(vg, float(np.nanmin(vg)), float(np.nanmax(vg)), palette="variance", alpha_val=180)
        folium.raster_layers.ImageOverlay(
            image=v_rgba,
            bounds=res["bounds_wgs84"],
            name="Kriging Prediction Variance",
            opacity=0.7,
            show=False,
        ).add_to(fmap)

    # Permanent GIS vector layers & underground storage tanks
    _add_permanent_gis_layers(fmap, geojson_layers, tanks_df)

    # Uploaded rainfall stations layer
    station_fg = folium.FeatureGroup(name="Rainfall Stations", show=True)
    for _, row in res["stations"].iterrows():
        folium.CircleMarker(
            location=[float(row["Latitude"]), float(row["Longitude"])],
            radius=6,
            color="#1E3A8A",
            fill=True,
            fill_color="#2563EB",
            fill_opacity=0.95,
            popup=folium.Popup(
                f"<b>{row['Station_Name']}</b><br/>Rainfall: <b>{row['Rainfall_mm']:.1f} mm</b><br/>"
                f"Lat: {row['Latitude']:.4f}, Lon: {row['Longitude']:.4f}",
                max_width=240,
            ),
            tooltip=f"{row['Station_Name']}: {row['Rainfall_mm']:.1f} mm",
        ).add_to(station_fg)
    station_fg.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.fit_bounds(res["bounds_wgs84"])
    st_folium(fmap, height=520, use_container_width=True, returned_objects=[])

    st.markdown(
        _add_legend_html(
            res["min_mm"],
            res["mean_mm"],
            res["max_mm"],
            f"Legend — {method} Interpolated Rainfall (mm) | Clipped to Lahore: {res.get('clipped', False)} | CRS: EPSG:4326 / UTM 43N",
            palette="blues",
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "Map Symbols: 🔵 Blue dots = Rainfall Stations · 🟢 Green dots = Underground Storage Tanks · "
        "Dashed Navy = Lahore District Boundary · Teal = Primary/Secondary Drains · Sky Blue = River Ravi · Gray = Primary Roads"
    )

    # Cross-Validation Comparison
    st.subheader("Interpolation Method Comparison (Leave-One-Out Cross-Validation)")
    cv = res.get("cross_validation", {})
    if cv.get("available"):
        cv_df = pd.DataFrame(cv["metrics"]).T.reset_index().rename(columns={"index": "Method"})
        st.dataframe(cv_df, use_container_width=True)
        st.success(f"Across **{cv['n_stations']} stations**, **{cv['best_method']}** achieved the lowest LOOCV RMSE.")
        fig_cv = px.bar(
            cv_df.melt(id_vars="Method", value_vars=["RMSE (mm)", "MAE (mm)"]),
            x="Method", y="value", color="variable", barmode="group",
            labels={"value": "Error (mm)", "variable": "Metric"},
            color_discrete_sequence=["#1D4ED8", "#0284C7"],
        )
        fig_cv.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_cv, use_container_width=True)

    # Downloads
    st.subheader("Export Spatial Outputs")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            f"Download {method} GeoTIFF (EPSG:32643)",
            data=export_geotiff_bytes(res["grid"], res["bounds_utm"]),
            file_name=f"lahore_{method.lower().replace(' ', '_')}_{yr_choice}.tif",
            mime="image/tiff",
        )
    with d2:
        st.download_button(
            f"Download {method} Raster Image (PNG)",
            data=render_map_png_bytes(res["grid"], res["min_mm"], res["max_mm"], upscale=5),
            file_name=f"lahore_{method.lower().replace(' ', '_')}_{yr_choice}.png",
            mime="image/png",
        )

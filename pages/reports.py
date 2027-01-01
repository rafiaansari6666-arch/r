"""Download Reports & Data Export Page – Rainfall Intelligence – Lahore."""

from __future__ import annotations

import io
import pandas as pd
import streamlit as st

from utils.interpolation_methods import export_geotiff_bytes, render_map_png_bytes
from utils.rainfall_statistics import compute_annual_station_totals, compute_monthly_summary
from utils.report_generator import build_pdf_report


def render() -> None:
    """Render the Download Reports & Data Exports page."""
    st.markdown(
        """
        <div class="page-header">
            <h1>Download Reports</h1>
            <p>Export PDF analytical reports, cleaned datasets, statistical summaries, predictions, and GIS rasters.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame | None = st.session_state.get("rainfall_df")
    if df is None or df.empty:
        st.info("No dataset loaded yet. Please upload a rainfall file on **Upload Rainfall Data**.")
        return

    filename = st.session_state.get("uploaded_filename", "rainfall_dataset")
    val_rep = st.session_state.get("validation_report")
    interp_res = st.session_state.get("last_interpolation")
    forecast_res = st.session_state.get("last_forecast")

    # 1. Complete PDF Analytical Report
    st.subheader("1. PDF Analytical Report")
    st.caption(
        "Includes dataset summary, quality control checks, historical statistics, trend tests, "
        "spatial interpolation map & cross-validation (if run), forecast metrics (if run), and key insights."
    )
    if st.button("Generate PDF Analytical Report", type="primary"):
        with st.spinner("Generating PDF report..."):
            pdf_bytes = build_pdf_report(
                df,
                filename=filename,
                validation_report=val_rep,
                interp_result=interp_res,
                forecast_result=forecast_res,
            )
            st.session_state["generated_pdf_bytes"] = pdf_bytes

    if st.session_state.get("generated_pdf_bytes"):
        st.download_button(
            "Download PDF Report",
            data=st.session_state["generated_pdf_bytes"],
            file_name="rainfall_intelligence_lahore_report.pdf",
            mime="application/pdf",
        )

    st.divider()

    # 2. Cleaned Dataset & Analysis Exports
    st.subheader("2. Cleaned Data & Statistical Tables")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "Cleaned Dataset (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="lahore_rainfall_cleaned.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Rainfall_Data")
        st.download_button(
            "Cleaned Dataset (Excel)",
            data=buf.getvalue(),
            file_name="lahore_rainfall_cleaned.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    with c3:
        annual_df = compute_annual_station_totals(df)
        st.download_button(
            "Annual Totals Summary (CSV)",
            data=annual_df.to_csv(index=False).encode("utf-8"),
            file_name="lahore_annual_rainfall_totals.csv",
            mime="text/csv",
            use_container_width=True,
        )

    c4, c5 = st.columns(2)
    with c4:
        if df["Month"].notna().any():
            monthly_df = compute_monthly_summary(df)
            st.download_button(
                "Monthly Summary (CSV)",
                data=monthly_df.to_csv(index=False).encode("utf-8"),
                file_name="lahore_monthly_rainfall_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with c5:
        if forecast_res and forecast_res.get("available"):
            st.download_button(
                "Forecast Results (CSV)",
                data=forecast_res["future_df"].to_csv(index=False).encode("utf-8"),
                file_name="lahore_rainfall_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.caption("Run **Rainfall Prediction** to enable prediction CSV export.")

    st.divider()

    # 3. Interpolation Raster Exports
    st.subheader("3. Spatial Interpolation Outputs")
    if interp_res and interp_res.get("ok"):
        r1, r2 = st.columns(2)
        with r1:
            tif = export_geotiff_bytes(interp_res["grid"], interp_res["bounds_utm"])
            st.download_button(
                f"Download {interp_res['method']} GeoTIFF",
                data=tif,
                file_name=f"lahore_{interp_res['method'].lower().replace(' ', '_')}.tif",
                mime="image/tiff",
                use_container_width=True,
            )
        with r2:
            png = render_map_png_bytes(interp_res["grid"], interp_res["min_mm"], interp_res["max_mm"], upscale=5)
            st.download_button(
                f"Download {interp_res['method']} Raster PNG",
                data=png,
                file_name=f"lahore_{interp_res['method'].lower().replace(' ', '_')}.png",
                mime="image/png",
                use_container_width=True,
            )
    else:
        st.caption("Run **Spatial Interpolation** first to enable GeoTIFF and raster PNG exports.")

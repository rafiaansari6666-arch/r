"""Data Preview Page – Rainfall Intelligence – Lahore."""

from __future__ import annotations

import io
import pandas as pd
import streamlit as st


def render() -> None:
    """Render the Data Preview & Filtering page."""
    st.markdown(
        """
        <div class="page-header">
            <h1>Data Preview</h1>
            <p>Inspect, filter, check missing values, and download the cleaned rainfall dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame | None = st.session_state.get("rainfall_df")
    if df is None or df.empty:
        st.info("No dataset loaded yet. Please upload a file on **Upload Rainfall Data**.")
        return

    st.caption(
        f"Active File: `{st.session_state.get('uploaded_filename')}` — "
        f"**{len(df):,} rows**, **{df['Station_Name'].dropna().nunique()} station(s)**"
    )

    # Interactive filter bar
    stations = sorted(df["Station_Name"].dropna().unique().tolist())
    c1, c2 = st.columns([2, 1])
    with c1:
        sel_stations = st.multiselect("Filter by Station", options=stations, default=stations)
    with c2:
        show_missing_only = st.checkbox("Show only rows with missing values", value=False)

    view_df = df[df["Station_Name"].isin(sel_stations)] if sel_stations else df.iloc[0:0]
    if show_missing_only:
        view_df = view_df[view_df.isna().any(axis=1)]

    st.dataframe(view_df, use_container_width=True, height=380)

    # Missing Value Analysis
    st.subheader("Missing Data Analysis")
    miss_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Count": [int(df[c].isna().sum()) for c in df.columns],
        "Missing %": [round(float(df[c].isna().mean() * 100.0), 2) for c in df.columns],
    })
    st.dataframe(miss_df, use_container_width=True)

    # Download buttons
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Cleaned CSV",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="lahore_rainfall_cleaned.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            view_df.to_excel(writer, index=False, sheet_name="Rainfall_Data")
        st.download_button(
            "Download Cleaned Excel (.xlsx)",
            data=buf.getvalue(),
            file_name="lahore_rainfall_cleaned.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

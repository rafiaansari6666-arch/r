"""
Upload Rainfall Data Page – Rainfall Intelligence – Lahore

Allows users to upload ONLY rainfall Excel (.xlsx, .xls) or CSV (.csv) files
(single or multiple files). Permanent GIS layers (Lahore boundary, drainage,
roads, River Ravi, and underground storage tanks) are already loaded from the
repository and never need to be uploaded by the user.

Uploaded rainfall data is kept strictly in Streamlit session state during the
active session and is never saved into the public GitHub repository.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from utils.data_processing import (
    FORMAT_ANNUAL,
    FORMAT_LONG,
    FORMAT_WIDE,
    FORMAT_WIDE_MONTHS,
    detect_format_and_columns,
    get_excel_sheet_names,
    read_uploaded_file,
    standardize_rainfall_dataframe,
)
from utils.gis_loader import attach_permanent_coordinates, normalize_station_name
from utils.validation import validate_rainfall_data

NON_STATION_ROWS = {"total", "average", "mean", "sum", "grand total"}


def _col_select_index(options: List[str], detected: Optional[str]) -> int:
    if detected and detected in options:
        return options.index(detected)
    return 0


def _infer_year_from_name(filename: str) -> Optional[int]:
    m = re.search(r"(19|20)\d{2}", filename)
    return int(m.group(0)) if m else None


def _clean_station_rows(std_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize station names and drop summary rows like 'Total' or 'Average'."""
    out = std_df.copy()
    out["Station_Name"] = out["Station_Name"].apply(
        lambda v: None if (pd.isna(v) or str(v).strip().lower() in NON_STATION_ROWS) else normalize_station_name(v)
    )
    out = out[out["Station_Name"].notna() & (out["Station_Name"] != "")].reset_index(drop=True)
    return out


def render() -> None:
    """Render the Upload Rainfall Data page (supports single or multiple rainfall files)."""
    st.markdown(
        """
        <div class="page-header">
            <h1>Upload Rainfall Data</h1>
            <p>Upload one or more rainfall Excel (.xlsx, .xls) or CSV (.csv) files. Permanent GIS layers are already loaded.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gis_layers = st.session_state.get("gis_layers", {})
    n_gis = len(gis_layers.get("geojson", {}))
    n_tanks = len(st.session_state.get("permanent_tanks", []))
    st.info(
        f"**Permanent GIS Datasets Active:** **{n_gis} GIS layer(s)** (including Lahore boundary, drainage, roads, and River Ravi) "
        f"plus **{n_tanks} underground storage tanks** are loaded automatically. "
        "You only need to upload your rainfall file(s) below."
    )

    uploaded_files = st.file_uploader(
        "Select Rainfall File(s) (.xlsx, .xls, .csv)",
        type=["xlsx", "xls", "csv"],
        accept_multiple_files=True,
        help="You can upload a single file or multiple yearly files (e.g., 2015.xls through 2025.xls). Files stay in memory only.",
    )

    if not uploaded_files:
        if st.session_state.get("rainfall_df") is not None:
            st.success(
                f"Active dataset in session: **{st.session_state.get('uploaded_filename')}** "
                f"({len(st.session_state['rainfall_df']):,} rows). Upload new file(s) above to replace it."
            )
        else:
            st.caption("Choose one or more Excel/CSV rainfall files above to begin.")
        return

    permanent_coords = st.session_state.get("permanent_station_coords", pd.DataFrame())
    boundary_gdf = gis_layers.get("utm", {}).get("lahore_district")
    boundary_wgs = gis_layers.get("wgs84", {}).get("lahore_district")

    # ------------------------------------------------------------------
    # Multi-file batch auto-ingestion mode (2+ files uploaded together)
    # ------------------------------------------------------------------
    if len(uploaded_files) > 1:
        st.subheader(f"Batch Upload Preview ({len(uploaded_files)} files)")
        st.caption(
            "Automatically detects columns, assigns years from filenames when needed, "
            "filters out summary rows (Total/Average), and joins permanent station coordinates."
        )

        frames: List[pd.DataFrame] = []
        raw_frames: List[pd.DataFrame] = []
        summary_rows = []
        has_monthly_any = False

        with st.spinner("Reading and standardizing uploaded rainfall files..."):
            for uf in uploaded_files:
                fbytes = uf.getvalue()
                fname = uf.name
                try:
                    raw = read_uploaded_file(fbytes, fname)
                    raw_frames.append(raw)
                    det = detect_format_and_columns(raw)
                    fmt = det["format_type"]
                    mapping = dict(det["mapping"])

                    # Handle legacy typo headers where 'Months' is actually station name (e.g. 2016.xls)
                    if mapping.get("station") is None:
                        st_guess = next((c for c in raw.columns if str(c).strip().lower() in ("months", "station", "station_name")), None)
                        if st_guess:
                            mapping["station"] = st_guess

                    if fmt == FORMAT_WIDE_MONTHS and mapping.get("year") is None:
                        inferred_yr = _infer_year_from_name(fname)
                        if inferred_yr is not None:
                            mapping["default_year"] = inferred_yr

                    std, pinfo = standardize_rainfall_dataframe(raw, fmt, mapping)
                    std = _clean_station_rows(std)
                    std = attach_permanent_coordinates(std, permanent_coords)
                    if pinfo.get("has_monthly_data"):
                        has_monthly_any = True
                    frames.append(std)
                    summary_rows.append({"File": fname, "Format": fmt, "Rows": len(std), "Status": "OK"})
                except Exception as exc:
                    summary_rows.append({"File": fname, "Format": "—", "Rows": 0, "Status": f"Error: {exc}"})

        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

        if not frames:
            st.error("None of the uploaded files could be parsed.")
            return

        combined = pd.concat(frames, ignore_index=True)
        has_coords = bool(combined["Latitude"].notna().any() and combined["Longitude"].notna().any())
        parse_info = {
            "source_format": "Multi-File Upload",
            "has_coordinates": has_coords,
            "has_monthly_data": has_monthly_any,
            "date_parse_failures": pd.DataFrame(),
            "rainfall_parse_failures": pd.DataFrame(),
            "coord_parse_failures": pd.DataFrame(),
        }
        report = validate_rainfall_data(combined, parse_info, boundary_gdf=boundary_wgs)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Combined Records", f"{len(combined):,}")
        m2.metric("Stations", f"{combined['Station_Name'].nunique()}")
        m3.metric("Missing Rainfall", f"{int(combined['Rainfall_mm'].isna().sum())}")
        m4.metric("Coordinates Linked", "Yes" if has_coords else "No")

        st.dataframe(combined.head(100), use_container_width=True, height=260)

        if st.button(f"Confirm & Load {len(frames)} File(s) into Session", type="primary"):
            st.session_state["raw_df"] = pd.concat(raw_frames, ignore_index=True) if raw_frames else combined
            st.session_state["rainfall_df"] = combined
            st.session_state["uploaded_filename"] = f"{len(frames)} rainfall files"
            st.session_state["dataset_meta"] = {
                "source_format": "Multi-File Upload",
                "has_coordinates": has_coords,
                "has_monthly_data": has_monthly_any,
                "sheet_name": None,
            }
            st.session_state["validation_report"] = report
            st.session_state["last_interpolation"] = None
            st.session_state["last_forecast"] = None
            st.session_state["generated_pdf_bytes"] = None
            st.success(
                f"Loaded **{len(combined):,} records** from **{len(frames)} file(s)** into your active session! "
                "Open **Home Dashboard**, **Rainfall Analysis**, or **Spatial Interpolation** to explore."
            )
        return

    # ------------------------------------------------------------------
    # Single-file interactive column mapping mode
    # ------------------------------------------------------------------
    uploaded_file = uploaded_files[0]
    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name
    ext = filename.lower().rsplit(".", 1)[-1]

    selected_sheet: Optional[str] = None
    if ext in ("xlsx", "xls"):
        try:
            sheets = get_excel_sheet_names(file_bytes, filename)
            selected_sheet = st.selectbox("Select Excel Worksheet", options=sheets) if len(sheets) > 1 else (sheets[0] if sheets else None)
        except Exception as exc:
            st.error(f"Could not inspect Excel worksheets: {exc}")
            return

    try:
        with st.spinner("Reading uploaded file..."):
            raw_df = read_uploaded_file(file_bytes, filename, sheet_name=selected_sheet)
    except Exception as exc:
        st.error(f"Failed to read '{filename}': {exc}")
        return

    if raw_df.empty:
        st.error("The uploaded file contains no rows.")
        return

    st.subheader("1. Raw Data Preview")
    st.caption(f"Showing up to 100 rows of `{filename}` ({len(raw_df):,} total rows, {len(raw_df.columns)} columns).")
    st.dataframe(raw_df.head(100), use_container_width=True, height=220)

    st.subheader("2. Format & Column Mapping")
    detection = detect_format_and_columns(raw_df)
    detected_format = detection["format_type"]
    detected_map = detection["mapping"]

    format_options = [FORMAT_LONG, FORMAT_ANNUAL, FORMAT_WIDE, FORMAT_WIDE_MONTHS]
    chosen_format = st.selectbox("Dataset Format", options=format_options, index=format_options.index(detected_format))
    col_options = ["<None>"] + list(raw_df.columns)

    c1, c2, c3 = st.columns(3)
    with c1:
        st_default = detected_map.get("station")
        if st_default is None:
            st_default = next((c for c in raw_df.columns if str(c).strip().lower() == "months"), None)
        station_choice = st.selectbox("Station Name Column", options=col_options, index=_col_select_index(col_options, st_default))
    with c2:
        lon_choice = st.selectbox("Longitude Column (Optional — auto-linked if omitted)", options=col_options, index=_col_select_index(col_options, detected_map.get("longitude")))
    with c3:
        lat_choice = st.selectbox("Latitude Column (Optional — auto-linked if omitted)", options=col_options, index=_col_select_index(col_options, detected_map.get("latitude")))

    mapping: Dict[str, Any] = {
        "station": None if station_choice == "<None>" else station_choice,
        "longitude": None if lon_choice == "<None>" else lon_choice,
        "latitude": None if lat_choice == "<None>" else lat_choice,
        "date": None,
        "year": None,
        "rainfall": None,
        "year_columns": [],
    }

    if chosen_format == FORMAT_LONG:
        d1, d2 = st.columns(2)
        with d1:
            date_choice = st.selectbox("Date Column *", options=col_options, index=_col_select_index(col_options, detected_map.get("date")))
            mapping["date"] = None if date_choice == "<None>" else date_choice
        with d2:
            rain_choice = st.selectbox("Rainfall (mm) Column *", options=col_options, index=_col_select_index(col_options, detected_map.get("rainfall")))
            mapping["rainfall"] = None if rain_choice == "<None>" else rain_choice
    elif chosen_format == FORMAT_ANNUAL:
        a1, a2 = st.columns(2)
        with a1:
            year_choice = st.selectbox("Year Column *", options=col_options, index=_col_select_index(col_options, detected_map.get("year")))
            mapping["year"] = None if year_choice == "<None>" else year_choice
        with a2:
            rain_choice = st.selectbox("Rainfall (mm) Column *", options=col_options, index=_col_select_index(col_options, detected_map.get("rainfall")))
            mapping["rainfall"] = None if rain_choice == "<None>" else rain_choice
    elif chosen_format == FORMAT_WIDE:
        default_ycols = detected_map.get("year_columns") or []
        mapping["year_columns"] = st.multiselect("Select Year Columns *", options=list(raw_df.columns), default=[c for c in default_ycols if c in raw_df.columns])
    elif chosen_format == FORMAT_WIDE_MONTHS:
        default_mcols = detected_map.get("month_columns") or []
        m1, m2, m3 = st.columns([2, 1, 1])
        with m1:
            mapping["month_columns"] = st.multiselect("Select Monthly Columns *", options=list(raw_df.columns), default=[c for c in default_mcols if c in raw_df.columns])
        with m2:
            year_choice = st.selectbox("Year Column (Optional)", options=col_options, index=_col_select_index(col_options, detected_map.get("year")))
            mapping["year"] = None if year_choice == "<None>" else year_choice
        with m3:
            if year_choice == "<None>":
                inferred = _infer_year_from_name(filename) or 2023
                mapping["default_year"] = int(st.number_input("Assign Year", min_value=1900, max_value=2100, value=inferred, step=1))

    try:
        std_df, parse_info = standardize_rainfall_dataframe(raw_df, chosen_format, mapping)
    except ValueError as exc:
        st.warning(f"Complete the required column mapping above: {exc}")
        return

    std_df = _clean_station_rows(std_df)
    std_df = attach_permanent_coordinates(std_df, permanent_coords)
    parse_info["has_coordinates"] = bool(std_df["Latitude"].notna().any() and std_df["Longitude"].notna().any())

    report = validate_rainfall_data(std_df, parse_info, boundary_gdf=boundary_wgs)

    st.subheader("3. Data-Quality Summary")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total Records", f"{report['total_rows']:,}")
    m2.metric("Missing Values", f"{report['total_missing']:,}")
    m3.metric("Duplicates", f"{report['duplicate_count']:,}")
    m4.metric("Invalid Coords", f"{report['invalid_coord_count']:,}")
    m5.metric("Negative Rain", f"{report['negative_count']:,}")
    m6.metric("Parse Errors", f"{report['date_error_count'] + report['rainfall_error_count']:,}")

    st.subheader("4. Standardized Dataset Preview & Load")
    st.dataframe(std_df.head(100), use_container_width=True, height=220)

    if st.button("Confirm & Load Dataset into Session", type="primary"):
        st.session_state["raw_df"] = raw_df
        st.session_state["rainfall_df"] = std_df
        st.session_state["uploaded_filename"] = filename
        st.session_state["dataset_meta"] = {
            "source_format": chosen_format,
            "has_coordinates": parse_info["has_coordinates"],
            "has_monthly_data": parse_info["has_monthly_data"],
            "sheet_name": selected_sheet,
        }
        st.session_state["validation_report"] = report
        st.session_state["last_interpolation"] = None
        st.session_state["last_forecast"] = None
        st.session_state["generated_pdf_bytes"] = None
        st.success(
            f"Loaded **{filename}** ({len(std_df):,} records) into your active session! "
            "Your file stays in memory only and is never committed to GitHub."
        )

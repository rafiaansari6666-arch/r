"""
Data loading, format detection, column mapping, and standardization utilities
for Rainfall Intelligence – Lahore.

Supports three single-file rainfall formats:
- Format A (Long): Station_Name | Longitude | Latitude | Date | Rainfall_mm
- Format B (Annual): Station_Name | Longitude | Latitude | Year | Rainfall_mm
- Format C (Wide): Station_Name | Longitude | Latitude | 2015 | 2016 | ... | 2025

Coordinates (Longitude, Latitude) are optional: if absent, statistical
analysis remains fully available while spatial mapping/interpolation is disabled.
"""

from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Canonical format identifiers
FORMAT_LONG = "Format A: Long (Date)"
FORMAT_ANNUAL = "Format B: Annual (Year)"
FORMAT_WIDE = "Format C: Wide (Year Columns)"
FORMAT_WIDE_MONTHS = "Format D: Wide (Monthly Columns)"

MONTH_ALIASES: Dict[str, int] = {
    "jan": 1, "january": 1, "m1": 1, "01": 1, "1": 1,
    "feb": 2, "february": 2, "febuary": 2, "m2": 2, "02": 2, "2": 2,
    "mar": 3, "march": 3, "m3": 3, "03": 3, "3": 3,
    "apr": 4, "april": 4, "m4": 4, "04": 4, "4": 4,
    "may": 5, "m5": 5, "05": 5, "5": 5,
    "jun": 6, "june": 6, "m6": 6, "06": 6, "6": 6,
    "jul": 7, "july": 7, "m7": 7, "07": 7, "7": 7,
    "aug": 8, "august": 8, "m8": 8, "08": 8, "8": 8,
    "sep": 9, "sept": 9, "september": 9, "m9": 9, "09": 9, "9": 9,
    "oct": 10, "october": 10, "m10": 10, "10": 10,
    "nov": 11, "november": 11, "m11": 11, "11": 11,
    "dec": 12, "december": 12, "m12": 12, "12": 12,
}

# Common column name aliases (lowercased, stripped)
COLUMN_ALIASES: Dict[str, List[str]] = {
    "station": [
        "station_name",
        "station",
        "st_name",
        "station_id",
        "site",
        "site_name",
        "gauge",
        "observatory",
        "location",
        "name",
    ],
    "longitude": [
        "longitude",
        "lon",
        "long",
        "lng",
        "x",
        "x_coord",
        "easting",
    ],
    "latitude": [
        "latitude",
        "lattitude",
        "lat",
        "y",
        "y_coord",
        "northing",
    ],
    "date": [
        "date",
        "obs_date",
        "observation_date",
        "timestamp",
        "datetime",
        "month_year",
        "time",
    ],
    "year": [
        "year",
        "yr",
        "years",
        "obs_year",
    ],
    "rainfall": [
        "rainfall_mm",
        "rainfall",
        "rain_mm",
        "rain",
        "precipitation_mm",
        "precipitation",
        "precip_mm",
        "precip",
        "prcp",
        "total_rainfall",
        "annual_rainfall",
        "mm",
    ],
}


def _normalize_col_name(name: Any) -> str:
    """Normalize a column header for case-insensitive alias matching."""
    text = str(name).strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"[^\w]", "", text)
    return text


def _is_year_column(col_name: Any) -> Optional[int]:
    """Return the 4-digit year if the column header represents a year (1900–2100)."""
    text = str(col_name).strip()
    # Handle float-formatted Excel year headers like "2015.0"
    if re.fullmatch(r"\d{4}\.0", text):
        text = text[:-2]
    if re.fullmatch(r"(19|20)\d{2}", text):
        year_val = int(text)
        if 1900 <= year_val <= 2100:
            return year_val
    return None


def _parse_month_column(col_name: Any) -> Optional[Tuple[int, Optional[int]]]:
    """
    Parse a wide-format monthly column header.
    Supports:
    - Plain month names/numbers: 'Jan', 'January', 'M1', '01' -> (month, None)
    - Year-Month headers: '2020-01', '2020_01', 'Jan-2020', 'Jan 2020' -> (month, year)
    Returns None if not recognized as a monthly column.
    """
    text = str(col_name).strip().lower()
    if text in MONTH_ALIASES:
        return MONTH_ALIASES[text], None

    # Pattern: YYYY-MM or YYYY_MM or YYYY/MM
    m_ym = re.fullmatch(r"((?:19|20)\d{2})[-_/](0?[1-9]|1[0-2])", text)
    if m_ym:
        return int(m_ym.group(2)), int(m_ym.group(1))

    # Pattern: Mon-YYYY or Mon YYYY or Mon_YYYY
    m_my = re.fullmatch(r"([a-z]+)[-_\s]+((?:19|20)\d{2})", text)
    if m_my and m_my.group(1) in MONTH_ALIASES:
        return MONTH_ALIASES[m_my.group(1)], int(m_my.group(2))

    # Pattern: YYYY-Mon or YYYY Mon
    m_ym_text = re.fullmatch(r"((?:19|20)\d{2})[-_\s]+([a-z]+)", text)
    if m_ym_text and m_ym_text.group(2) in MONTH_ALIASES:
        return MONTH_ALIASES[m_ym_text.group(2)], int(m_ym_text.group(1))

    return None


def load_boundary_file(file_bytes: bytes, filename: str):
    """
    Load a user-provided study-area boundary file (GeoJSON, Shapefile ZIP, or GeoPackage)
    into a GeoDataFrame in EPSG:4326.
    """
    import tempfile
    from pathlib import Path
    import geopandas as gpd

    ext = filename.lower().rsplit(".", 1)[-1]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / filename
        tmp_path.write_bytes(file_bytes)

        if ext in ("geojson", "json", "gpkg"):
            gdf = gpd.read_file(tmp_path)
        elif ext == "zip":
            gdf = gpd.read_file(f"zip://{tmp_path}")
        else:
            raise ValueError(
                f"Unsupported boundary format '.{ext}'. Upload GeoJSON (.geojson/.json), "
                "Shapefile (.zip), or GeoPackage (.gpkg)."
            )

    if gdf.empty:
        raise ValueError("The uploaded boundary file contains no geometries.")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    return gdf


def get_excel_sheet_names(file_bytes: bytes, filename: str) -> List[str]:
    """Return sheet names for an uploaded Excel (.xlsx / .xls) file."""
    ext = filename.lower().rsplit(".", 1)[-1]
    engine = "xlrd" if ext == "xls" else "openpyxl"
    excel_file = pd.ExcelFile(io.BytesIO(file_bytes), engine=engine)
    return list(excel_file.sheet_names)


def read_uploaded_file(
    file_bytes: bytes,
    filename: str,
    sheet_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Read an uploaded CSV or Excel file into a raw Pandas DataFrame.
    Does not alter data values; only strips leading/trailing whitespace from headers.
    """
    ext = filename.lower().rsplit(".", 1)[-1]

    if ext == "csv":
        last_error: Optional[Exception] = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
                df.columns = [str(c).strip() for c in df.columns]
                return df
            except UnicodeDecodeError as exc:
                last_error = exc
        raise ValueError(
            f"Unable to decode CSV file '{filename}'. Last error: {last_error}"
        )

    if ext in ("xlsx", "xls"):
        engine = "xlrd" if ext == "xls" else "openpyxl"
        target_sheet = sheet_name if sheet_name is not None else 0
        df = pd.read_excel(
            io.BytesIO(file_bytes),
            sheet_name=target_sheet,
            engine=engine,
        )
        df.columns = [str(c).strip() for c in df.columns]
        return df

    raise ValueError(
        f"Unsupported file extension '.{ext}'. Please upload .xlsx, .xls, or .csv."
    )


def _match_column(columns: List[str], aliases: List[str]) -> Optional[str]:
    """Find the first column matching any alias (exact normalized match first, then substring)."""
    norm_map = {_normalize_col_name(col): col for col in columns}
    for alias in aliases:
        if alias in norm_map:
            return norm_map[alias]
    for alias in aliases:
        for norm_col, orig_col in norm_map.items():
            if len(alias) >= 4 and alias in norm_col:
                return orig_col
    return None


def detect_format_and_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Automatically detect the dataset format (Long, Annual, or Wide) and
    map raw columns to canonical roles.

    Returns a dictionary with:
    - format_type: detected format constant
    - confidence: "high", "medium", or "low"
    - mapping: dict with keys station, longitude, latitude, date, year, rainfall, year_columns
    - notes: list of human-readable detection notes
    """
    columns = [str(c) for c in df.columns]
    notes: List[str] = []

    station_col = _match_column(columns, COLUMN_ALIASES["station"])
    lon_col = _match_column(columns, COLUMN_ALIASES["longitude"])
    lat_col = _match_column(columns, COLUMN_ALIASES["latitude"])
    date_col = _match_column(columns, COLUMN_ALIASES["date"])
    year_col = _match_column(columns, COLUMN_ALIASES["year"])
    rain_col = _match_column(columns, COLUMN_ALIASES["rainfall"])

    # Detect wide-format year columns (e.g., 2015, 2016, ..., 2025)
    year_columns: List[str] = [
        col for col in columns if _is_year_column(col) is not None
    ]
    # Detect wide-format monthly columns (e.g., Jan..Dec or 2020-01..2020-12)
    month_columns: List[str] = [
        col for col in columns if _parse_month_column(col) is not None
    ]

    # Decide format
    if len(month_columns) >= 3 and date_col is None:
        format_type = FORMAT_WIDE_MONTHS
        confidence = "high" if (station_col or year_col) else "medium"
        notes.append(
            f"Detected {len(month_columns)} monthly columns ({month_columns[0]}–{month_columns[-1]})."
        )
    elif len(year_columns) >= 2 and date_col is None:
        format_type = FORMAT_WIDE
        confidence = "high" if station_col else "medium"
        notes.append(
            f"Detected {len(year_columns)} year columns ({year_columns[0]}–{year_columns[-1]})."
        )
    elif date_col is not None:
        format_type = FORMAT_LONG
        confidence = "high" if (station_col and rain_col) else "medium"
        notes.append(f"Detected date column '{date_col}' for Long format.")
    elif year_col is not None and rain_col is not None:
        format_type = FORMAT_ANNUAL
        confidence = "high" if station_col else "medium"
        notes.append(f"Detected year column '{year_col}' and rainfall column '{rain_col}'.")
    else:
        # Fallback heuristics
        format_type = FORMAT_LONG
        confidence = "low"
        notes.append(
            "Could not confidently auto-detect all required columns. "
            "Please verify or select the column mapping below."
        )

    if lon_col and lat_col:
        notes.append(f"Detected coordinates: Longitude='{lon_col}', Latitude='{lat_col}'.")
    else:
        notes.append(
            "No coordinate columns (Longitude/Latitude) detected. "
            "Statistical analysis will work; spatial mapping & interpolation will be disabled."
        )

    return {
        "format_type": format_type,
        "confidence": confidence,
        "mapping": {
            "station": station_col,
            "longitude": lon_col,
            "latitude": lat_col,
            "date": date_col,
            "year": year_col,
            "rainfall": rain_col,
            "year_columns": year_columns,
            "month_columns": month_columns,
        },
        "notes": notes,
    }


def standardize_rainfall_dataframe(
    raw_df: pd.DataFrame,
    format_type: str,
    mapping: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convert raw uploaded DataFrame into the canonical schema without silently
    dropping or altering invalid records.

    Canonical columns:
    - Station_Name (str)
    - Longitude (float, NaN if unavailable)
    - Latitude (float, NaN if unavailable)
    - Date (datetime64[ns], NaT if Annual/Wide or unparseable)
    - Year (Int64)
    - Month (Int64, <NA> if Annual/Wide)
    - Rainfall_mm (float)

    Also tracks raw parse-failure diagnostics in `parse_info` so the validation
    module can surface them transparently to the user.
    """
    df = raw_df.copy()
    station_col = mapping.get("station")
    lon_col = mapping.get("longitude")
    lat_col = mapping.get("latitude")

    has_coordinates = bool(lon_col and lat_col and lon_col in df.columns and lat_col in df.columns)

    # Helper to safely extract station names
    if station_col and station_col in df.columns:
        station_series = df[station_col].astype("string").str.strip()
    else:
        station_series = pd.Series(["Lahore Station"] * len(df), index=df.index, dtype="string")

    # Helper to extract coordinates without dropping bad values
    if has_coordinates:
        raw_lon = df[lon_col]
        raw_lat = df[lat_col]
        lon_series = pd.to_numeric(raw_lon, errors="coerce")
        lat_series = pd.to_numeric(raw_lat, errors="coerce")
    else:
        raw_lon = pd.Series([np.nan] * len(df), index=df.index)
        raw_lat = pd.Series([np.nan] * len(df), index=df.index)
        lon_series = pd.Series([np.nan] * len(df), index=df.index, dtype=float)
        lat_series = pd.Series([np.nan] * len(df), index=df.index, dtype=float)

    parse_info: Dict[str, Any] = {
        "source_format": format_type,
        "has_coordinates": has_coordinates,
        "has_monthly_data": False,
        "date_parse_failures": pd.DataFrame(),
        "rainfall_parse_failures": pd.DataFrame(),
        "coord_parse_failures": pd.DataFrame(),
    }

    if format_type == FORMAT_LONG:
        date_col = mapping.get("date")
        rain_col = mapping.get("rainfall")
        if not date_col or date_col not in df.columns:
            raise ValueError("Date column must be selected for Long format.")
        if not rain_col or rain_col not in df.columns:
            raise ValueError("Rainfall column must be selected for Long format.")

        raw_dates = df[date_col]
        parsed_dates = pd.to_datetime(raw_dates, errors="coerce")

        # Identify rows where raw date was non-empty but failed to parse
        bad_date_mask = raw_dates.notna() & (raw_dates.astype(str).str.strip() != "") & parsed_dates.isna()
        if bad_date_mask.any():
            parse_info["date_parse_failures"] = pd.DataFrame(
                {
                    "Row": df.index[bad_date_mask] + 1,
                    "Station_Name": station_series[bad_date_mask],
                    "Raw_Date": raw_dates[bad_date_mask].astype(str),
                }
            )

        raw_rain = df[rain_col]
        parsed_rain = pd.to_numeric(raw_rain, errors="coerce")
        bad_rain_mask = raw_rain.notna() & (raw_rain.astype(str).str.strip() != "") & parsed_rain.isna()
        if bad_rain_mask.any():
            parse_info["rainfall_parse_failures"] = pd.DataFrame(
                {
                    "Row": df.index[bad_rain_mask] + 1,
                    "Station_Name": station_series[bad_rain_mask],
                    "Raw_Rainfall": raw_rain[bad_rain_mask].astype(str),
                }
            )

        std_df = pd.DataFrame(
            {
                "Station_Name": station_series,
                "Longitude": lon_series,
                "Latitude": lat_series,
                "Date": parsed_dates,
                "Year": parsed_dates.dt.year.astype("Int64"),
                "Month": parsed_dates.dt.month.astype("Int64"),
                "Rainfall_mm": parsed_rain,
            }
        )
        parse_info["has_monthly_data"] = bool(std_df["Month"].dropna().nunique() > 1 or std_df["Date"].notna().any())

    elif format_type == FORMAT_ANNUAL:
        year_col = mapping.get("year")
        rain_col = mapping.get("rainfall")
        if not year_col or year_col not in df.columns:
            raise ValueError("Year column must be selected for Annual format.")
        if not rain_col or rain_col not in df.columns:
            raise ValueError("Rainfall column must be selected for Annual format.")

        parsed_years = pd.to_numeric(df[year_col], errors="coerce").round().astype("Int64")
        raw_rain = df[rain_col]
        parsed_rain = pd.to_numeric(raw_rain, errors="coerce")

        bad_rain_mask = raw_rain.notna() & (raw_rain.astype(str).str.strip() != "") & parsed_rain.isna()
        if bad_rain_mask.any():
            parse_info["rainfall_parse_failures"] = pd.DataFrame(
                {
                    "Row": df.index[bad_rain_mask] + 1,
                    "Station_Name": station_series[bad_rain_mask],
                    "Raw_Rainfall": raw_rain[bad_rain_mask].astype(str),
                }
            )

        std_df = pd.DataFrame(
            {
                "Station_Name": station_series,
                "Longitude": lon_series,
                "Latitude": lat_series,
                "Date": pd.NaT,
                "Year": parsed_years,
                "Month": pd.Series([pd.NA] * len(df), index=df.index, dtype="Int64"),
                "Rainfall_mm": parsed_rain,
            }
        )
        parse_info["has_monthly_data"] = False

    elif format_type == FORMAT_WIDE:
        year_columns: List[str] = mapping.get("year_columns") or []
        valid_year_cols = [c for c in year_columns if c in df.columns]
        if not valid_year_cols:
            raise ValueError("At least one Year column must be selected for Wide format.")

        wide_base = pd.DataFrame(
            {
                "Station_Name": station_series,
                "Longitude": lon_series,
                "Latitude": lat_series,
            }
        )
        for ycol in valid_year_cols:
            wide_base[ycol] = df[ycol]

        melted = wide_base.melt(
            id_vars=["Station_Name", "Longitude", "Latitude"],
            value_vars=valid_year_cols,
            var_name="Year_Raw",
            value_name="Rainfall_Raw",
        )
        parsed_years = (
            melted["Year_Raw"]
            .apply(lambda v: _is_year_column(v) if _is_year_column(v) is not None else np.nan)
            .astype("Int64")
        )
        parsed_rain = pd.to_numeric(melted["Rainfall_Raw"], errors="coerce")

        bad_rain_mask = (
            melted["Rainfall_Raw"].notna()
            & (melted["Rainfall_Raw"].astype(str).str.strip() != "")
            & parsed_rain.isna()
        )
        if bad_rain_mask.any():
            parse_info["rainfall_parse_failures"] = pd.DataFrame(
                {
                    "Station_Name": melted.loc[bad_rain_mask, "Station_Name"],
                    "Year": parsed_years[bad_rain_mask],
                    "Raw_Rainfall": melted.loc[bad_rain_mask, "Rainfall_Raw"].astype(str),
                }
            )

        std_df = pd.DataFrame(
            {
                "Station_Name": melted["Station_Name"],
                "Longitude": melted["Longitude"],
                "Latitude": melted["Latitude"],
                "Date": pd.NaT,
                "Year": parsed_years,
                "Month": pd.Series([pd.NA] * len(melted), index=melted.index, dtype="Int64"),
                "Rainfall_mm": parsed_rain,
            }
        )
        parse_info["has_monthly_data"] = False

    elif format_type == FORMAT_WIDE_MONTHS:
        month_columns: List[str] = mapping.get("month_columns") or []
        valid_month_cols = [c for c in month_columns if c in df.columns]
        if not valid_month_cols:
            raise ValueError("At least one Monthly column must be selected for Wide Monthly format.")

        year_col = mapping.get("year")
        default_year = mapping.get("default_year")
        has_year_col = bool(year_col and year_col in df.columns)

        wide_base = pd.DataFrame(
            {
                "Station_Name": station_series,
                "Longitude": lon_series,
                "Latitude": lat_series,
            }
        )
        if has_year_col:
            wide_base["_Row_Year"] = pd.to_numeric(df[year_col], errors="coerce").round().astype("Int64")
        elif default_year is not None:
            wide_base["_Row_Year"] = pd.Series([int(default_year)] * len(df), index=df.index, dtype="Int64")
        else:
            wide_base["_Row_Year"] = pd.Series([pd.NA] * len(df), index=df.index, dtype="Int64")

        for mcol in valid_month_cols:
            wide_base[mcol] = df[mcol]

        melted = wide_base.melt(
            id_vars=["Station_Name", "Longitude", "Latitude", "_Row_Year"],
            value_vars=valid_month_cols,
            var_name="Month_Raw",
            value_name="Rainfall_Raw",
        )

        parsed_pairs = melted["Month_Raw"].apply(_parse_month_column)
        parsed_months = parsed_pairs.apply(lambda p: p[0] if p else np.nan).astype("Int64")
        header_years = parsed_pairs.apply(lambda p: p[1] if (p and p[1] is not None) else np.nan).astype("Int64")
        parsed_years = header_years.fillna(melted["_Row_Year"]).astype("Int64")

        parsed_dates = pd.to_datetime(
            {
                "year": parsed_years.astype("float"),
                "month": parsed_months.astype("float"),
                "day": 1,
            },
            errors="coerce",
        )
        parsed_rain = pd.to_numeric(melted["Rainfall_Raw"], errors="coerce")

        bad_rain_mask = (
            melted["Rainfall_Raw"].notna()
            & (melted["Rainfall_Raw"].astype(str).str.strip() != "")
            & parsed_rain.isna()
        )
        if bad_rain_mask.any():
            parse_info["rainfall_parse_failures"] = pd.DataFrame(
                {
                    "Station_Name": melted.loc[bad_rain_mask, "Station_Name"],
                    "Year": parsed_years[bad_rain_mask],
                    "Month": parsed_months[bad_rain_mask],
                    "Raw_Rainfall": melted.loc[bad_rain_mask, "Rainfall_Raw"].astype(str),
                }
            )

        std_df = pd.DataFrame(
            {
                "Station_Name": melted["Station_Name"],
                "Longitude": melted["Longitude"],
                "Latitude": melted["Latitude"],
                "Date": parsed_dates,
                "Year": parsed_years,
                "Month": parsed_months,
                "Rainfall_mm": parsed_rain,
            }
        )
        parse_info["has_monthly_data"] = True

    else:
        raise ValueError(f"Unsupported format type: {format_type}")

    # Track coordinate parse failures (non-empty raw coord that turned into NaN)
    if has_coordinates and format_type not in (FORMAT_WIDE, FORMAT_WIDE_MONTHS):
        bad_lon = raw_lon.notna() & (raw_lon.astype(str).str.strip() != "") & lon_series.isna()
        bad_lat = raw_lat.notna() & (raw_lat.astype(str).str.strip() != "") & lat_series.isna()
        bad_coord = bad_lon | bad_lat
        if bad_coord.any():
            parse_info["coord_parse_failures"] = pd.DataFrame(
                {
                    "Row": df.index[bad_coord] + 1,
                    "Station_Name": station_series[bad_coord],
                    "Raw_Longitude": raw_lon[bad_coord].astype(str),
                    "Raw_Latitude": raw_lat[bad_coord].astype(str),
                }
            )

    std_df = std_df.reset_index(drop=True)
    return std_df, parse_info

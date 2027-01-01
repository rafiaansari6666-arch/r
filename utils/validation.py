"""
Non-destructive data validation utilities for Rainfall Intelligence – Lahore.

Checks uploaded, standardized rainfall data for:
1. Missing values
2. Duplicate records
3. Invalid coordinates (and Lahore bounding-box advisory)
4. Negative rainfall values
5. Incorrect date formats
6. Unusual / extreme rainfall values

Never silently deletes or modifies user data; returns a structured report
for transparent review.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def validate_rainfall_data(
    std_df: pd.DataFrame,
    parse_info: Dict[str, Any],
    boundary_gdf: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Run comprehensive quality checks on the standardized DataFrame and return
    a structured validation report with counts and offending row slices.
    """
    total_rows = len(std_df)
    has_coords = bool(parse_info.get("has_coordinates", False))

    # 1. Missing values per core column
    core_cols = ["Station_Name", "Year", "Rainfall_mm"]
    if parse_info.get("has_monthly_data"):
        core_cols.append("Date")
    if has_coords:
        core_cols.extend(["Longitude", "Latitude"])

    missing_summary: Dict[str, int] = {}
    for col in core_cols:
        if col in std_df.columns:
            missing_summary[col] = int(std_df[col].isna().sum())
    total_missing = sum(missing_summary.values())

    missing_rows = std_df[std_df[core_cols].isna().any(axis=1)].copy()

    # 2. Duplicate records
    if parse_info.get("has_monthly_data") and std_df["Date"].notna().any():
        dup_subset = ["Station_Name", "Date"]
    else:
        dup_subset = ["Station_Name", "Year"]
    dup_mask = std_df.duplicated(subset=dup_subset, keep=False)
    duplicate_rows = std_df[dup_mask].copy()
    duplicate_count = int(std_df.duplicated(subset=dup_subset, keep="first").sum())

    # 3. Invalid coordinates & optional user-provided study-area boundary check
    invalid_coord_rows = pd.DataFrame()
    outside_lahore_rows = pd.DataFrame()
    boundary_checked = False
    if has_coords:
        lon = std_df["Longitude"]
        lat = std_df["Latitude"]
        out_of_global = (
            lon.notna()
            & lat.notna()
            & ((lon < -180) | (lon > 180) | (lat < -90) | (lat > 90))
        )
        partial_coord = lon.isna() ^ lat.isna()
        invalid_coord_mask = out_of_global | partial_coord
        invalid_coord_rows = std_df[invalid_coord_mask].copy()

        valid_coord_mask = lon.notna() & lat.notna() & (~invalid_coord_mask)
        if boundary_gdf is not None and not boundary_gdf.empty and valid_coord_mask.any():
            import geopandas as gpd

            boundary_checked = True
            valid_subset = std_df[valid_coord_mask].copy()
            pts = gpd.GeoSeries(
                gpd.points_from_xy(valid_subset["Longitude"], valid_subset["Latitude"]),
                crs="EPSG:4326",
            )
            boundary_geom = (
                boundary_gdf.geometry.union_all()
                if hasattr(boundary_gdf.geometry, "union_all")
                else boundary_gdf.geometry.unary_union
            )
            inside_mask = pts.within(boundary_geom) | pts.touches(boundary_geom)
            outside_lahore_rows = valid_subset[~inside_mask.values].copy()

    coord_parse_failures = parse_info.get("coord_parse_failures", pd.DataFrame())

    # 4. Negative rainfall values
    neg_mask = std_df["Rainfall_mm"].notna() & (std_df["Rainfall_mm"] < 0)
    negative_rows = std_df[neg_mask].copy()

    # 5. Incorrect date formats
    date_parse_failures = parse_info.get("date_parse_failures", pd.DataFrame())
    rainfall_parse_failures = parse_info.get("rainfall_parse_failures", pd.DataFrame())

    # 6. Unusual rainfall values (statistical IQR + physical upper bound)
    valid_rain = std_df["Rainfall_mm"].dropna()
    valid_non_neg = valid_rain[valid_rain >= 0]
    unusual_rows = pd.DataFrame()
    upper_fence = np.nan

    if len(valid_non_neg) >= 8:
        q1 = float(valid_non_neg.quantile(0.25))
        q3 = float(valid_non_neg.quantile(0.75))
        iqr = q3 - q1
        # Use 3 * IQR (extreme outlier fence) and at least 300 mm/obs to avoid flagging normal monsoon months
        upper_fence = max(q3 + 3.0 * iqr, 300.0 if parse_info.get("has_monthly_data") else 1800.0)
        unusual_mask = std_df["Rainfall_mm"].notna() & (std_df["Rainfall_mm"] > upper_fence)
        unusual_rows = std_df[unusual_mask].copy()
    elif len(valid_non_neg) > 0:
        physical_cap = 500.0 if parse_info.get("has_monthly_data") else 3000.0
        upper_fence = physical_cap
        unusual_mask = std_df["Rainfall_mm"].notna() & (std_df["Rainfall_mm"] > physical_cap)
        unusual_rows = std_df[unusual_mask].copy()

    # Determine overall status
    critical_issues = (
        len(negative_rows)
        + len(invalid_coord_rows)
        + len(date_parse_failures)
        + len(rainfall_parse_failures)
    )
    warnings = total_missing + duplicate_count + len(unusual_rows) + len(outside_lahore_rows)

    if critical_issues > 0:
        status = "Issues Found"
    elif warnings > 0:
        status = "Warnings"
    else:
        status = "Passed"

    return {
        "status": status,
        "total_rows": total_rows,
        "missing_summary": missing_summary,
        "total_missing": total_missing,
        "missing_rows": missing_rows,
        "duplicate_count": duplicate_count,
        "duplicate_rows": duplicate_rows,
        "invalid_coord_count": len(invalid_coord_rows) + len(coord_parse_failures),
        "invalid_coord_rows": invalid_coord_rows,
        "coord_parse_failures": coord_parse_failures,
        "boundary_checked": boundary_checked,
        "outside_lahore_count": len(outside_lahore_rows),
        "outside_lahore_rows": outside_lahore_rows,
        "negative_count": len(negative_rows),
        "negative_rows": negative_rows,
        "date_error_count": len(date_parse_failures),
        "date_parse_failures": date_parse_failures,
        "rainfall_error_count": len(rainfall_parse_failures),
        "rainfall_parse_failures": rainfall_parse_failures,
        "unusual_count": len(unusual_rows),
        "unusual_rows": unusual_rows,
        "unusual_threshold_mm": None if np.isnan(upper_fence) else round(float(upper_fence), 2),
    }

"""
ReportLab PDF analytical report generator for Rainfall Intelligence – Lahore.

Generates downloadable PDF reports strictly from uploaded data, calculated
statistics, interpolation outputs, cross-validation tables, ML evaluation,
and local AI insights. Never invents references, statistics, or findings.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.ai_insights import generate_ai_insights
from utils.interpolation_methods import render_map_png_bytes
from utils.rainfall_statistics import (
    compute_annual_station_totals,
    compute_monthly_summary,
    linear_trend,
    mann_kendall_test,
    sens_slope,
)


def _table(rows, col_widths=None) -> Table:
    tbl = Table(rows, colWidths=col_widths, hAlign="LEFT")
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    return tbl


def build_pdf_report(
    df: pd.DataFrame,
    filename: str = "Uploaded Dataset",
    validation_report: Optional[Dict[str, Any]] = None,
    interp_result: Optional[Dict[str, Any]] = None,
    forecast_result: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Create a complete analytical PDF report and return raw PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.7 * cm,
        title="Rainfall Intelligence – Lahore Analytical Report",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=colors.HexColor("#1E3A8A"), fontSize=17, spaceAfter=4)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=colors.HexColor("#1D4ED8"), fontSize=11.5, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9, leading=12.5, spaceAfter=5)

    story = []
    story.append(Paragraph("Rainfall Intelligence – Lahore", h1))
    story.append(Paragraph("Analytical Rainfall Report | Study Area: Lahore, Punjab, Pakistan", body))
    story.append(Paragraph(
        f"Source File: <b>{filename}</b> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | "
        "Projected CRS for Spatial Analysis: EPSG:32643 (UTM Zone 43N)",
        body,
    ))
    story.append(Spacer(1, 6))

    # 1. Dataset & Quality Control
    story.append(Paragraph("1. Dataset Summary & Quality Control", h2))
    valid = df.dropna(subset=["Rainfall_mm"]) if df is not None and not df.empty else pd.DataFrame()
    n_stations = int(df["Station_Name"].dropna().nunique()) if not df.empty else 0
    yrs = df["Year"].dropna() if not df.empty else pd.Series(dtype=int)
    yr_range = f"{int(yrs.min())}–{int(yrs.max())}" if not yrs.empty else "N/A"
    story.append(Paragraph(
        f"Total rows: <b>{len(df):,}</b> | Valid rainfall observations: <b>{len(valid):,}</b> | "
        f"Stations: <b>{n_stations}</b> | Study period: <b>{yr_range}</b>.",
        body,
    ))
    if validation_report:
        q_rows = [
            ["Check", "Count", "Status"],
            ["Missing Values (core columns)", validation_report.get("total_missing", 0), "Reviewed"],
            ["Duplicate Records", validation_report.get("duplicate_count", 0), "Reviewed"],
            ["Invalid Coordinates", validation_report.get("invalid_coord_count", 0), "Reviewed"],
            ["Negative Rainfall Values", validation_report.get("negative_count", 0), "Reviewed"],
            ["Unusual / Extreme Values", validation_report.get("unusual_count", 0), "Flagged Only"],
        ]
        story.append(_table(q_rows, [8 * cm, 3 * cm, 5 * cm]))
        story.append(Spacer(1, 6))

    # 2. Historical Statistics & Trend
    story.append(Paragraph("2. Historical Rainfall Statistics & Trend Analysis", h2))
    if not valid.empty:
        annual_df = compute_annual_station_totals(valid)
        mean_ann = float(annual_df["Mean_Annual_Total_mm"].mean()) if not annual_df.empty else 0.0
        story.append(Paragraph(
            f"Mean annual station total: <b>{mean_ann:,.1f} mm/yr</b> | "
            f"Mean observation: <b>{valid['Rainfall_mm'].mean():,.2f} mm</b> | "
            f"Maximum: <b>{valid['Rainfall_mm'].max():,.1f} mm</b> | "
            f"Minimum: <b>{valid['Rainfall_mm'].min():,.1f} mm</b> | "
            f"Std. Dev.: <b>{valid['Rainfall_mm'].std(ddof=1):,.2f} mm</b>.",
            body,
        ))
        if len(annual_df) >= 2:
            x = annual_df["Year"].to_numpy(dtype=float)
            y = annual_df["Mean_Annual_Total_mm"].to_numpy(dtype=float)
            lin = linear_trend(x, y)
            mk = mann_kendall_test(y)
            s_slope, _ = sens_slope(x, y)
            story.append(Paragraph(
                f"Linear trend: <b>{lin['slope']:+.2f} mm/yr</b> (R² = {lin['r_squared']:.3f}) | "
                f"Sen's slope: <b>{s_slope:+.2f} mm/yr</b> | "
                f"Mann-Kendall Z = <b>{mk['Z']}</b> (p = <b>{mk['p_value']}</b>) — {mk['trend']}.",
                body,
            ))

        # Station summary table (top 18 stations)
        st_sum = (
            valid.groupby("Station_Name", as_index=False)["Rainfall_mm"]
            .agg(Obs="count", Total="sum", Mean="mean", Max="max")
            .sort_values("Mean", ascending=False)
            .head(18)
        )
        s_rows = [["Station", "Obs.", "Total (mm)", "Mean (mm)", "Max (mm)"]]
        for _, r in st_sum.iterrows():
            s_rows.append([
                str(r["Station_Name"]), int(r["Obs"]),
                f"{r['Total']:,.1f}", f"{r['Mean']:,.1f}", f"{r['Max']:,.1f}",
            ])
        story.append(Spacer(1, 4))
        story.append(_table(s_rows, [6.2 * cm, 1.8 * cm, 3 * cm, 3 * cm, 2.8 * cm]))

    # 3. Spatial Interpolation & Cross-Validation
    story.append(Paragraph("3. Spatial Interpolation & Model Comparison", h2))
    if interp_result and interp_result.get("ok"):
        story.append(Paragraph(
            f"Method: <b>{interp_result['method']}</b> | CRS: <b>{interp_result['crs']}</b> | "
            f"Min: <b>{interp_result['min_mm']} mm</b> | Mean: <b>{interp_result['mean_mm']} mm</b> | "
            f"Max: <b>{interp_result['max_mm']} mm</b>.",
            body,
        ))
        try:
            png_bytes = render_map_png_bytes(interp_result["grid"], interp_result["min_mm"], interp_result["max_mm"], upscale=3)
            story.append(RLImage(io.BytesIO(png_bytes), width=7.5 * cm, height=7.5 * cm))
            story.append(Spacer(1, 4))
        except Exception:
            pass
        cv = interp_result.get("cross_validation", {})
        if cv.get("available"):
            cv_rows = [["Method", "RMSE (mm)", "MAE (mm)", "Mean Error (mm)", "R²"]]
            for m_name, vals in cv["metrics"].items():
                cv_rows.append([m_name, vals["RMSE (mm)"], vals["MAE (mm)"], vals["Mean Error (mm)"], vals["R²"]])
            story.append(_table(cv_rows, [4.6 * cm, 3 * cm, 3 * cm, 3.4 * cm, 2.8 * cm]))
            story.append(Paragraph(f"Lowest Leave-One-Out Cross-Validation RMSE: <b>{cv['best_method']}</b> ({cv['n_stations']} stations).", body))
    else:
        story.append(Paragraph("No spatial interpolation output has been generated in the current session.", body))

    # 4. Rainfall Prediction
    story.append(Paragraph("4. Future Rainfall Prediction Evaluation", h2))
    if forecast_result and forecast_result.get("available"):
        story.append(Paragraph(
            f"Series: <b>{forecast_result['station']}</b> | Training months: <b>{forecast_result['train_months']}</b> | "
            f"Testing months: <b>{forecast_result['test_months']}</b> | Best model: <b>{forecast_result['best_model']}</b>.",
            body,
        ))
        f_rows = [["Model", "MAE (mm)", "RMSE (mm)", "R²"]]
        for m_name, vals in forecast_result["metrics"].items():
            f_rows.append([m_name, vals["MAE (mm)"], vals["RMSE (mm)"], vals["R²"]])
        story.append(_table(f_rows, [6 * cm, 3.5 * cm, 3.5 * cm, 3.8 * cm]))
        story.append(Spacer(1, 4))
        story.append(Paragraph(forecast_result["disclaimer"], body))
    elif forecast_result:
        story.append(Paragraph(f"Prediction not generated: {forecast_result.get('reason')}", body))
    else:
        story.append(Paragraph("No forecasting model run in the current session.", body))

    # 5. Analytical Insights
    story.append(Paragraph("5. Key Analytical Insights", h2))
    insights = generate_ai_insights(df, forecast_result)
    for sec in insights.get("sections", []):
        clean_body = sec["body"].replace("**", "").replace("*", "")
        story.append(Paragraph(f"<b>{sec['title']}:</b> {clean_body}", body))

    doc.build(story)
    return buf.getvalue()

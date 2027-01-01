"""Rainfall Prediction Page – Rainfall Intelligence – Lahore."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.prediction_models import run_monthly_forecast


def render() -> None:
    """Render the AI / ML Rainfall Prediction page."""
    st.markdown(
        """
        <div class="page-header">
            <h1>Rainfall Prediction</h1>
            <p>Chronological machine-learning &amp; statistical forecasting (Baseline, Linear Regression, Random Forest, Gradient Boosting).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame | None = st.session_state.get("rainfall_df")
    if df is None or df.empty:
        st.info("No dataset loaded yet. Please upload a rainfall file on **Upload Rainfall Data**.")
        return

    stations = ["All Stations (Lahore Mean)"] + sorted(df["Station_Name"].dropna().unique().tolist())
    c1, c2 = st.columns([2, 1])
    with c1:
        sel_station = st.selectbox("Select Station or City Mean", options=stations, key="pred_station")
    with c2:
        horizon = st.slider("Forecast Period (Months)", min_value=3, max_value=24, value=12, step=1)

    with st.spinner("Training and evaluating chronological forecasting models..."):
        res = run_monthly_forecast(df, station=sel_station, forecast_months=horizon)

    st.session_state["last_forecast"] = res

    if not res.get("available"):
        st.warning(res.get("reason", "Insufficient data for forecasting."))
        st.info(
            "Tip: Upload monthly rainfall data covering at least 2 continuous years (24+ months) "
            "to enable chronological lag-based forecasting."
        )
        return

    st.info(
        f"**Chronological Split (no data leakage):** Earlier **{res['train_months']} months** used for training; "
        f"most recent **{res['test_months']} months** held out for testing. "
        f"**Best test-set model (lowest RMSE):** **{res['best_model']}**."
    )
    st.caption(f"⚠️ {res['disclaimer']}")

    # Model Evaluation Table & Chart
    st.subheader("Model Evaluation on Held-Out Test Period")
    metrics_df = pd.DataFrame(res["metrics"]).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(metrics_df, use_container_width=True)

    fig_err = px.bar(
        metrics_df.melt(id_vars="Model", value_vars=["MAE (mm)", "RMSE (mm)"]),
        x="Model",
        y="value",
        color="variable",
        barmode="group",
        labels={"value": "Error (mm)", "variable": "Metric"},
        color_discrete_sequence=["#1D4ED8", "#0284C7"],
    )
    fig_err.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_err, use_container_width=True)

    # Actual vs Predicted (Test) & Future Projections Chart
    st.subheader("Observed Test Values vs Model Predictions & Future Projections")
    test_df = res["test_df"]
    future_df = res["future_df"]
    best_col = f"{res['best_model']} (mm)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_df["Period"],
            y=test_df["Observed (mm)"],
            mode="lines+markers",
            name="Observed (Test Period)",
            line=dict(color="#0F172A", width=2.5),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_df["Period"],
            y=test_df[best_col],
            mode="lines",
            name=f"Predicted Test — {res['best_model']}",
            line=dict(color="#1D4ED8", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_df["Period"],
            y=future_df[best_col],
            mode="lines+markers",
            name=f"Projected Future ({res['best_model']})",
            line=dict(color="#DC2626", width=2, dash="dot"),
            marker=dict(size=6),
        )
    )
    fig.update_layout(
        xaxis_title="Month (YYYY-MM)",
        yaxis_title="Monthly Rainfall (mm)",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Forecast Table & CSV Download
    st.subheader(f"Projected Monthly Rainfall ({horizon} Months Ahead — Not Measured Data)")
    st.dataframe(future_df, use_container_width=True)
    st.download_button(
        "Download Prediction Results (CSV)",
        data=future_df.to_csv(index=False).encode("utf-8"),
        file_name=f"lahore_rainfall_forecast_{horizon}m.csv",
        mime="text/csv",
    )

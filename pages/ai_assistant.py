"""AI Insights & Local Rainfall Assistant Page – Rainfall Intelligence – Lahore."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.ai_insights import answer_data_question, generate_ai_insights


def render() -> None:
    """Render the AI Insights & interactive local Q&A page (no paid API key required)."""
    st.markdown(
        """
        <div class="page-header">
            <h1>AI Insights &amp; Rainfall Assistant</h1>
            <p>Local Python-based analytical explanations grounded strictly in your uploaded data — no API key required.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df: pd.DataFrame | None = st.session_state.get("rainfall_df")
    if df is None or df.empty:
        st.info("No dataset loaded yet. Please upload a rainfall file on **Upload Rainfall Data**.")
        return

    forecast_res = st.session_state.get("last_forecast")
    insights = generate_ai_insights(df, forecast_result=forecast_res)

    st.subheader("Automated Analytical Summary")
    if insights.get("ready"):
        for sec in insights["sections"]:
            with st.container(border=True):
                st.markdown(f"### {sec['title']}")
                st.markdown(sec["body"])
    else:
        st.warning("Not enough valid rainfall values to generate insights.")

    st.divider()
    st.subheader("Ask the Rainfall Assistant")
    st.caption(
        "Example questions: *What was the average rainfall in 2020?* · "
        "*Compare rainfall between 2015 and 2025.* · *Which station recorded the highest rainfall?* · "
        "*Which month had the highest rainfall?* · *Explain the difference between IDW, Spline and Kriging.*"
    )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for role, text in st.session_state["chat_history"]:
        with st.chat_message(role):
            st.markdown(text)

    user_q = st.chat_input("Ask a question about your uploaded rainfall dataset...")
    if user_q:
        st.session_state["chat_history"].append(("user", user_q))
        with st.chat_message("user"):
            st.markdown(user_q)

        reply = answer_data_question(user_q, df, forecast_result=forecast_res)
        st.session_state["chat_history"].append(("assistant", reply))
        with st.chat_message("assistant"):
            st.markdown(reply)

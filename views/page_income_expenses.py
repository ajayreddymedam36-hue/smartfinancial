"""Explore income and expense records from the supplied dataset."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import financial_analysis as fa
from modules.ui_helpers import RED, format_number, metric_card


def render():
    month = st.session_state.active_month
    source = st.session_state.get("source_data", fa.SOURCE_DATA)
    categories = st.session_state.get("expense_categories", fa.EXPENSE_CATEGORIES)
    records = fa.source_records_for_month(month, source=source)
    summary = fa.monthly_summary(st.session_state.data.loc[month], categories=categories)

    st.title("💰 Income and Expense Dataset")
    st.caption(
        f"All figures on this page come from {len(records):,} source records for {month}. "
        "The dataset does not specify a currency."
    )

    left, right = st.columns(2)
    with left:
        metric_card("Monthly income total", format_number(summary["income"]), "neutral")
    with right:
        metric_card("Monthly expense total", format_number(summary["total_expenses"]), "negative")

    category_table = pd.DataFrame({
        "Dataset category": categories,
        "Expense total": [summary["expenses"][category] for category in categories],
    })
    category_table["Expense total"] = category_table["Expense total"].map(format_number)
    st.subheader("Expense totals grouped by the dataset's category column")
    st.dataframe(category_table, hide_index=True)

    fig = go.Figure(go.Bar(
        x=[summary["expenses"][category] for category in categories],
        y=categories,
        orientation="h",
        marker_color=RED,
    ))
    fig.update_layout(
        title=f"Dataset expense totals by category — {month}",
        xaxis_title="Dataset amount",
        height=400,
    )
    st.plotly_chart(fig)

    st.subheader(f"Original dataset rows for {month}")
    if "user_id" in records.columns:
        users = sorted(records["user_id"].dropna().unique().tolist())
        selected_user = st.selectbox("Filter by user ID", ["All users"] + users, key="dataset_user_filter")
        if selected_user != "All users":
            records = records.loc[records["user_id"] == selected_user]
    st.caption(f"Showing {len(records):,} original dataset rows and all {len(source.columns)} columns.")
    st.dataframe(records, hide_index=True, use_container_width=True)
    st.download_button(
        "Download displayed source rows (CSV)",
        records.to_csv(index=False).encode("utf-8"),
        file_name=f"finance_dataset_{month}.csv",
        mime="text/csv",
    )

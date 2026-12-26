"""Explore the active personal-finance dataset."""
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from modules import financial_analysis as fa


def render():
    source = st.session_state.get("source_data", fa.SOURCE_DATA)
    dataset_name = st.session_state.get("dataset_name", "personal_finance_tracker_dataset.txt")
    st.title("🗂️ Personal Finance Dataset Explorer")
    st.caption(f"Source: {dataset_name}")

    metrics = st.columns(4)
    metrics[0].metric("Rows", f"{len(source):,}")
    metrics[1].metric("Columns", f"{len(source.columns):,}")
    unique_users = f"{source['user_id'].nunique():,}" if "user_id" in source.columns else "N/A"
    metrics[2].metric("Unique users", unique_users)
    metrics[3].metric("Calendar months", f"{source['date'].dt.to_period('M').nunique():,}")

    st.write(
        f"Date range: **{source['date'].min().date()} – {source['date'].max().date()}**. "
        f"Missing cells: **{int(source.isna().sum().sum())}**."
    )
    st.subheader("Dataset schema")
    schema = pd.DataFrame({
        "Column": source.columns,
        "Data type": [str(dtype) for dtype in source.dtypes],
        "Distinct values": [source[column].nunique() for column in source.columns],
    })
    st.dataframe(schema, hide_index=True, use_container_width=True)

    st.subheader("Source data preview")
    st.dataframe(source.head(20), hide_index=True, use_container_width=True)
    download_name = f"{os.path.splitext(dataset_name)[0]}.csv"
    st.download_button(
        "Download complete active dataset (CSV)",
        source.to_csv(index=False).encode("utf-8"),
        file_name=download_name,
        mime="text/csv",
    )

    st.subheader("Source-based category summary")
    category_summary = source.groupby("category", as_index=False).agg(
        Records=("category", "size"),
        Expense_total=("monthly_expense_total", "sum"),
        Average_expense=("monthly_expense_total", "mean"),
    ).sort_values("Expense_total", ascending=False)
    st.dataframe(category_summary, hide_index=True, use_container_width=True)
    fig = px.bar(
        category_summary,
        x="category",
        y="Expense_total",
        title="Sum of monthly_expense_total by source category",
        labels={"category": "Dataset category", "Expense_total": "Dataset amount"},
    )
    st.plotly_chart(fig)

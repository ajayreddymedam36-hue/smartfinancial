"""Module 1 - Dashboard: summary cards, pie chart, bar chart and monthly summary."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules import financial_analysis as fa
from modules.ui_helpers import (GREEN, GREY, MID_BLUE, RED, TEAL, format_number, kind_for, metric_card)


def render():
    month = st.session_state.active_month
    source = st.session_state.get("source_data", fa.SOURCE_DATA)
    categories = st.session_state.get("expense_categories", fa.EXPENSE_CATEGORIES)
    category_labels = fa.get_category_labels(categories)
    s = fa.monthly_summary(st.session_state.data.loc[month], categories=categories)
    record_count = len(fa.source_records_for_month(month, source=source))

    st.title("📊 Dashboard")
    st.caption(f"Financial overview for **{month}**, aggregated from {record_count:,} source records. "
               "Amounts use the dataset's units; its currency is unspecified.")

    c = st.columns(5)
    with c[0]:
        metric_card("Total monthly income", format_number(s["income"]), "neutral")
    with c[1]:
        metric_card("Total monthly expenses", format_number(s["total_expenses"]), "negative",
                    f"{s['expense_ratio']:.1f}% of income")
    with c[2]:
        metric_card("Actual savings", format_number(s["savings"]), "positive",
                    f"{s['savings_pct']:.1f}% of income")
    with c[3]:
        metric_card("Investment amount", format_number(s["investment"]), "positive",
                    f"{s['investment_ratio']:.1f}% of income")
    with c[4]:
        metric_card("Remaining balance", format_number(s["remaining"]), kind_for(s["remaining"]),
                    "income − expenses")

    c = st.columns(3)
    with c[0]:
        metric_card("Savings percentage", f"{s['savings_pct']:.1f}%", "positive", "savings ÷ income × 100")
    with c[1]:
        metric_card("Expense ratio", f"{s['expense_ratio']:.1f}%", "negative", "expenses ÷ income × 100")
    with c[2]:
        metric_card("Unallocated after savings & investment", format_number(s["unallocated"]),
                    kind_for(s["unallocated"]), "remaining − savings − investment")

    if s["remaining"] < 0:
        st.error("⚠️ Your expenses are higher than your income this month (negative balance).")
    elif s["unallocated"] < 0:
        st.warning("Your planned savings + investment are more than the money left after expenses.")

    left, right = st.columns(2)
    with left:
        spent = {category_labels[k]: v for k, v in s["expenses"].items() if v > 0}
        if spent:
            fig = px.pie(names=list(spent), values=list(spent.values()), hole=0.4,
                         title="Expense distribution", color_discrete_sequence=px.colors.qualitative.Set3)
            fig.update_traces(textinfo="percent+label")
            st.plotly_chart(fig)
        else:
            st.info("No expenses entered for this month.")
    with right:
        labels = ["Income", "Expenses", "Actual savings", "Investment", "Remaining"]
        values = [s["income"], s["total_expenses"], s["savings"], s["investment"], s["remaining"]]
        colors = [MID_BLUE, RED, GREEN, TEAL, GREEN if s["remaining"] >= 0 else RED]
        fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors, text=[format_number(v) for v in values],
                               textposition="outside"))
        fig.update_layout(title="Income, expenses, savings and balance", yaxis_title="Dataset amount")
        st.plotly_chart(fig)

    # Matplotlib chart: how the income is used
    if s["income"] > 0:
        st.subheader("How is the income used?")
        parts = [("Expenses", s["total_expenses"], RED), ("Savings", s["savings"], GREEN),
                 ("Investment", s["investment"], TEAL), ("Unallocated", max(s["unallocated"], 0), GREY)]
        fig, ax = plt.subplots(figsize=(9, 1.8))
        start = 0
        for name, value, color in parts:
            ax.barh(0, value, left=start, color=color, label=f"{name}: {format_number(value)}")
            start += value
        ax.axvline(s["income"], color="#0B2A5B", linestyle="--", linewidth=1.5)
        ax.text(s["income"], 0.45, " Income", color="#0B2A5B", fontsize=9, va="bottom")
        ax.set_xlim(0, max(s["income"], start) * 1.05)
        ax.set_yticks([])
        ax.set_xlabel("Dataset amount")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=4, frameon=False, fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Monthly financial summary (all dataset periods)")
    table = fa.summary_table(st.session_state.data, categories=categories)
    shown = table.copy()
    for col in ["Income", "Expenses", "Savings", "Investment", "Remaining"]:
        shown[col] = table[col].map(format_number)
    shown["Savings %"] = table["Savings %"].map(lambda v: f"{v:.1f}%")
    st.dataframe(shown)

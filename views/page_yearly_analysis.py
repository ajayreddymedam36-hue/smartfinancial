"""Module 10 - Monthly and Yearly Financial Analysis using matrices."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from modules import financial_analysis as fa
from modules.ui_helpers import GREEN, MID_BLUE, RED, format_number, kind_for, metric_card


def render():
    st.title("📅 Monthly and Yearly Financial Analysis")
    available_months = st.session_state.get("months", fa.MONTHS)
    categories_list = st.session_state.get("expense_categories", fa.EXPENSE_CATEGORIES)
    category_labels = fa.get_category_labels(categories_list)
    category_count = len(categories_list)
    st.caption("Expense matrix: one row per period, one column per source category.")

    st.subheader("Source-derived monthly aggregates")
    st.caption("Read-only: sums are calculated directly from the active dataset.")
    df = st.session_state.data
    st.dataframe(df, use_container_width=True)

    if len(available_months) > 1:
        first, last = st.select_slider("Calendar periods to analyse", options=available_months,
                                       value=(available_months[0], available_months[-1]),
                                       key="ya_range")
        months = available_months[available_months.index(first): available_months.index(last) + 1]
    else:
        first = last = available_months[0]
        months = list(available_months)
    result = fa.yearly_analysis(df, months, categories=categories_list)
    E, m = result["E"], len(months)

    st.subheader(f"Results for {first} – {last}  ({m} period{'s' if m > 1 else ''})")
    saved_total = float(result["left_over"].sum())
    c = st.columns(4)
    with c[0]:
        metric_card("Total expenses", format_number(result["yearly_total"]), "negative")
    with c[1]:
        metric_card("Average monthly expense", format_number(result["average"]), "neutral")
    with c[2]:
        metric_card("Total income", format_number(float(result["income"].sum())), "neutral")
    with c[3]:
        metric_card("Money left after expenses", format_number(saved_total), kind_for(saved_total))

    st.markdown("#### Matrix representation")
    st.latex(r"E_{" + f"{m}" + r"\times " + f"{category_count}" + r"} \times \mathbf{1}_{" +
             f"{category_count}" + r"\times 1} = T_{" + f"{m}" + r"\times 1}"
             r"\qquad\qquad \mathbf{1}_{1\times " + f"{m}" + r"} \times E = C_{1\times " +
             f"{category_count}" + "}")
    summary = pd.DataFrame({"Total expenses (E × 1)": result["monthly_totals"].flatten(),
                            "Income": result["income"].flatten(),
                            "Left over (income − expenses)": result["left_over"].flatten()}, index=months)
    st.dataframe(summary.map(format_number) if hasattr(summary, "map") else summary.applymap(format_number))

    left, right = st.columns(2)
    with left:
        long = pd.DataFrame(E, index=months, columns=[category_labels[c] for c in categories_list])
        fig = px.bar(long, x=long.index, y=long.columns, title="Monthly expenses by category",
                     labels={"value": "Dataset amount", "x": "", "variable": "Category"})
        st.plotly_chart(fig)
    with right:
        totals = result["category_totals"].flatten()
        order = np.argsort(totals)[::-1]
        fig = px.bar(x=[category_labels[categories_list[i]] for i in order], y=totals[order],
                     title="Category totals (1 × E)", labels={"x": "", "y": "Dataset amount"},
                     color_discrete_sequence=[RED])
        st.plotly_chart(fig)

    st.markdown("#### Savings trend")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(months, result["income"].flatten(), marker="o", color=MID_BLUE, label="Income")
    ax.plot(months, result["monthly_totals"].flatten(), marker="o", color=RED, label="Expenses")
    ax.plot(months, result["left_over"].flatten(), marker="o", color=GREEN, label="Left over")
    ax.plot(months, result["entered_savings"].flatten(), marker="s", linestyle="--", color="#00897B",
            label="Actual savings")
    ax.set_ylabel("Dataset amount")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    plt.xticks(rotation=45)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Category-wise spending changes (month-to-month change matrix D)")
    if m < 2:
        st.info("Select at least two months to see changes.")
    else:
        changes = pd.DataFrame(result["changes"], index=[f"{months[i]} → {months[i+1]}" for i in range(m - 1)],
                               columns=[category_labels[c] for c in categories_list])
        fig = px.imshow(changes, color_continuous_scale="RdYlGn_r", color_continuous_midpoint=0, aspect="auto",
                        title="Change in spending (dataset units): red = increase, green = decrease")
        st.plotly_chart(fig)
        st.dataframe(changes.map(lambda v: f"{v:+,.0f}") if hasattr(changes, "map")
                     else changes.applymap(lambda v: f"{v:+,.0f}"))

    st.markdown("#### Category summary")
    categories = [category_labels[c] for c in categories_list]
    totals = result["category_totals"].flatten()
    share = totals / totals.sum() * 100 if totals.sum() > 0 else np.zeros_like(totals)
    peak = [months[int(np.argmax(E[:, j]))] if E[:, j].max() > 0 else "–" for j in range(E.shape[1])]
    st.dataframe(pd.DataFrame({"Category": categories, "Total": [format_number(v) for v in totals],
                               "Monthly average": [format_number(v / m) for v in totals],
                               "Share of spending": [f"{v:.1f}%" for v in share],
                               "Highest in": peak}), hide_index=True)

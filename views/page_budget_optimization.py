"""Represent observed dataset expenses as a category-allocation matrix."""
from fractions import Fraction

import pandas as pd
import streamlit as st

from modules import financial_analysis as fa
from modules.matrix_operations import multiply
from modules.ui_helpers import format_number, latex_matrix_decimal, show_steps


def render():
    month = st.session_state.active_month
    source = st.session_state.get("source_data", fa.SOURCE_DATA)
    categories = st.session_state.get("expense_categories", fa.EXPENSE_CATEGORIES)
    summary = fa.monthly_summary(st.session_state.data.loc[month], categories=categories)
    st.title("🎯 Dataset Expense Allocation")
    st.markdown(
        "This page does not invent a budget or forecast. It reconstructs the selected period's observed "
        "category totals using the matrix product **R = P × A**, where *P* contains category shares "
        "calculated from the dataset and *A* is that period's observed total expense."
    )

    st.subheader(f"Observed financial totals — {month}")
    columns = st.columns(4)
    columns[0].metric("Income total", format_number(summary["income"]))
    columns[1].metric("Expense total", format_number(summary["total_expenses"]))
    columns[2].metric("Actual savings", format_number(summary["savings"]))
    columns[3].metric("Investment amount", format_number(summary["investment"]))

    amounts = [Fraction(str(summary["expenses"][category])) for category in categories]
    total = sum(amounts, Fraction(0))
    if total == 0:
        st.info("The selected dataset period contains no classified expenses to represent.")
        return

    proportions = [[amount / total] for amount in amounts]
    available = [[total]]
    reconstructed, steps = multiply(proportions, available)
    st.subheader("Matrix representation from source category totals")
    st.latex(
        r"P_{" + f"{len(proportions)}" + r"\times 1} \times "
        r"A_{1\times 1} = R_{" + f"{len(proportions)}" + r"\times 1}"
    )
    st.latex(
        r"P = " + latex_matrix_decimal(proportions, 4)
        + r",\quad A = " + latex_matrix_decimal(available, 2)
        + r",\quad R = P \times A = " + latex_matrix_decimal(reconstructed, 2)
    )
    with st.expander("Show the matrix multiplication steps"):
        show_steps(steps)

    table = pd.DataFrame({
        "Dataset category": categories,
        "Observed expense": [float(value) for value in amounts],
        "Share of expenses": [f"{float(value / total * 100):.2f}%" for value in amounts],
        "Matrix result": [float(row[0]) for row in reconstructed],
    })
    for column in ("Observed expense", "Matrix result"):
        table[column] = table[column].map(format_number)
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        f"Source records in this period: {len(fa.source_records_for_month(month, source=source)):,}. "
        "Amounts are shown in dataset units because the source file does not specify a currency."
    )

"""Concise project overview."""
import streamlit as st

from modules import financial_analysis as fa


def render():
    source = st.session_state.get("source_data", fa.SOURCE_DATA)
    dataset_name = st.session_state.get("dataset_name", "personal_finance_tracker_dataset.txt")
    months = st.session_state.get("months", fa.MONTHS)
    categories = st.session_state.get("expense_categories", fa.EXPENSE_CATEGORIES)
    source_label = dataset_name if st.session_state.get("data_source") == "uploaded" else f"data/{dataset_name}"

    st.title("ℹ️ About")
    st.markdown("""
**Smart Personal Finance Matrix Analyzer** uses the active personal-finance dataset to calculate
monthly totals, category spending, savings, investments, and matrix-based trends.
""")
    st.subheader("Dataset")
    st.markdown(f"""
- Source file: `{source_label}`
- Records: **{len(source):,}**; columns: **{len(source.columns)}**
- Date range: **{source['date'].min().date()} – {source['date'].max().date()}**
- Calendar periods: **{len(months)}**; source categories: **{len(categories)}**
- Missing cells: **{int(source.isna().sum().sum())}**
""")
    st.subheader("Main operations")
    st.markdown("""
- Group records by calendar month.
- Sum `monthly_income`, `actual_savings`, and `investment_amount`.
- Group `monthly_expense_total` by source `category`.
- Calculate monthly totals, category totals, remaining balance, and period-to-period changes.
- Use matrix multiplication to represent monthly totals and category totals.
- Calculate descriptive statistics, linear regression and Pearson correlation.
""")
    st.info("The source file does not specify a currency, so the app displays dataset amounts without "
            "assuming rupees or dollars.")

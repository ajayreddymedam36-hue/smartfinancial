"""Smart Personal Finance Matrix Analyzer."""
import hashlib
import io

import streamlit as st

st.set_page_config(page_title="SMART PERSONAL FINANCE MATRIX ANALYZER",
                   page_icon="💹", layout="wide")

from modules import financial_analysis as fa
from views import (page_about, page_advanced_analysis, page_budget_optimization,
                   page_dashboard,
                   page_dataset_explorer, page_income_expenses, page_yearly_analysis)

CSS = """
<style>
.stApp { background: linear-gradient(180deg, #FFFFFF 0%, #F3F8FF 100%); }
h1, h2, h3, h4 { color: #0B2A5B !important; }
[data-testid="stSidebar"] { background-color: #E8F3FF; }
.metric-card { background:#FFFFFF; border-radius:12px; padding:14px 16px; margin-bottom:10px;
               box-shadow:0 2px 8px rgba(11,42,91,0.10); border-left:6px solid #1E6FD9; }
.metric-label { font-size:0.85rem; color:#4A6285; font-weight:600; }
.metric-value { font-size:1.5rem; font-weight:700; }
.metric-note  { font-size:0.75rem; color:#6B7C93; min-height:1em; }
.banner { background:linear-gradient(90deg,#0B2A5B,#1E6FD9); color:#FFFFFF; padding:10px 14px;
          border-radius:10px; font-weight:700; letter-spacing:0.5px; text-align:center; }
div.stButton > button, div.stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button
    { background:#1E6FD9; color:#FFFFFF; border:0; border-radius:8px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Page name -> function that draws the page.  The order is the sidebar order.
PAGES = {
    "1. Dashboard": page_dashboard.render,
    "2. Dataset Records": page_income_expenses.render,
    "3. Monthly & Yearly Matrix Analysis": page_yearly_analysis.render,
    "4. Dataset Expense Allocation": page_budget_optimization.render,
    "5. Dataset Explorer": page_dataset_explorer.render,
    "6. About": page_about.render,
    "7. Advanced Mathematical Analysis": page_advanced_analysis.render,
}

def _reset_dataset_widgets():
    """Clear page-scoped filter/slider widget keys when the active dataset changes."""
    for key in ("ya_range", "dataset_user_filter"):
        st.session_state.pop(key, None)


def _set_default_dataset():
    """Load the bundled dataset into session state."""
    _reset_dataset_widgets()
    st.session_state.source_data = fa.SOURCE_DATA
    st.session_state.dataset_name = "personal_finance_tracker_dataset.txt"
    st.session_state.expense_categories = fa.EXPENSE_CATEGORIES
    st.session_state.months = fa.MONTHS
    st.session_state.data = fa.load_monthly_data()
    st.session_state.data_source = "personal_finance_tracker_dataset"
    st.session_state.upload_signature = None


def _set_uploaded_dataset(uploaded_file, raw_bytes, signature):
    """Validate and activate a user-uploaded CSV/TXT dataset."""
    source_df = fa.load_uploaded_dataset(io.BytesIO(raw_bytes))
    _reset_dataset_widgets()
    st.session_state.source_data = source_df
    st.session_state.dataset_name = uploaded_file.name
    st.session_state.expense_categories = fa.get_expense_categories(source_df)
    st.session_state.months = fa.get_months(source_df)
    st.session_state.data = fa.load_monthly_data(source_df)
    st.session_state.data_source = "uploaded"
    st.session_state.upload_signature = signature


# Ensure session state is initialized with the default dataset.
if "data_source" not in st.session_state:
    _set_default_dataset()

with st.sidebar:
    st.markdown('<div class="banner">💹 PERSONAL FINANCE MATRIX ANALYZER</div>',
                unsafe_allow_html=True)
    st.caption("Dataset-driven personal finance analysis")
    page = st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed")
    st.divider()

    uploaded_file = st.file_uploader(
        "📤 Upload dataset (CSV / TXT)",
        type=["csv", "txt"],
        key="dataset_uploader",
        help="Upload a CSV-formatted file containing the required finance columns.",
    )
    upload_error = None
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        signature = (uploaded_file.name, len(raw_bytes), hashlib.md5(raw_bytes).hexdigest())
        if st.session_state.get("upload_signature") != signature:
            try:
                _set_uploaded_dataset(uploaded_file, raw_bytes, signature)
            except ValueError as error:
                upload_error = str(error)
                if st.session_state.get("data_source") != "personal_finance_tracker_dataset":
                    _set_default_dataset()
        if upload_error:
            st.error(f"Upload rejected: {upload_error}")
        else:
            st.success(f"Using **{uploaded_file.name}** ({len(st.session_state.source_data):,} rows)")
    elif st.session_state.get("data_source") != "personal_finance_tracker_dataset":
        _set_default_dataset()

    with st.expander("Required columns", expanded=False):
        st.caption(
            "CSV/TXT must include: `date`, `monthly_income`, `monthly_expense_total`, "
            "`category`, `actual_savings`, `investment_amount`. "
            "Optional columns (such as `user_id` or the full 25-column format) are kept automatically."
        )

    if st.session_state.get("active_month") not in st.session_state.months:
        st.session_state.active_month = st.session_state.months[0]

    st.selectbox("📅 Select period", st.session_state.months, key="active_month",
                 help="Calendar month derived from the active dataset.")
    st.caption(f"Dataset: {st.session_state.dataset_name} · "
               f"{len(st.session_state.source_data):,} records · "
               f"{len(st.session_state.source_data.columns)} columns")

PAGES[page]()

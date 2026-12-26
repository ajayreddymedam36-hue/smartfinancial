"""Opens every page of the Streamlit app and exercises its controls (no browser needed)."""
import os

import pytest
from streamlit.testing.v1 import AppTest

from modules import financial_analysis as fa

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
PAGES = ["1. Dashboard", "2. Dataset Records", "3. Monthly & Yearly Matrix Analysis",
         "4. Dataset Expense Allocation", "5. Dataset Explorer", "6. About",
         "7. Advanced Mathematical Analysis"]


def open_page(page):
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    at.sidebar.radio(key="nav").set_value(page).run()
    return at


def texts(at):
    return " ".join([m.value for m in at.markdown] + [e.value for e in at.error] + [s.value for s in at.success]
                    + [w.value for w in at.warning] + [i.value for i in at.info] + [l.value for l in at.latex])


@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs(page):
    assert not open_page(page).exception


def test_budget_page_reconstructs_dataset_expenses():
    at = open_page("4. Dataset Expense Allocation")
    assert not at.exception and not at.error
    assert at.session_state["data"].loc[fa.MONTHS[0], fa.EXPENSE_CATEGORIES].sum() > 0


def test_expense_page_shows_original_dataset_rows():
    at = open_page("2. Dataset Records")
    assert not at.exception
    assert at.dataframe[-1].value.shape[1] == len(fa.DATASET_COLUMNS)
    assert at.dataframe[-1].value["date"].astype(str).str.startswith(fa.MONTHS[0]).all()


def test_month_selection_changes_dashboard():
    at = open_page("1. Dashboard")
    period = fa.MONTHS[-1]
    at.sidebar.selectbox(key="active_month").set_value(period).run()
    assert not at.exception
    assert at.session_state["active_month"] == period
    assert at.session_state["data"].loc[period, "Income"] == pytest.approx(
        fa.load_monthly_data().loc[period, "Income"]
    )


def test_monthly_financial_data_is_aggregated_from_source():
    monthly = fa.load_monthly_data()
    period = fa.MONTHS[0]
    source_rows = fa.source_records_for_month(period)
    assert monthly.shape == (58, 13)
    assert monthly.loc[period, "Income"] == pytest.approx(source_rows["monthly_income"].sum())
    assert monthly.loc[period, "Savings"] == pytest.approx(source_rows["actual_savings"].sum())


def test_advanced_analysis_page_has_three_tabs():
    at = open_page("7. Advanced Mathematical Analysis")
    assert not at.exception
    assert len(at.tabs) == 3
    assert len(at.get("plotly_chart")) >= 1

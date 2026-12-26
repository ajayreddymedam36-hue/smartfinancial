"""Tests for dynamic CSV/TXT dataset upload and analysis."""
import io
import os

import pytest
from streamlit.testing.v1 import AppTest

from modules import advanced_analysis as aa
from modules import financial_analysis as fa

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
PAGES = [
    "1. Dashboard",
    "2. Dataset Records",
    "3. Monthly & Yearly Matrix Analysis",
    "4. Dataset Expense Allocation",
    "5. Dataset Explorer",
    "6. About",
    "7. Advanced Mathematical Analysis",
]

SAMPLE_MINIMAL_CSV = (
    "date,monthly_income,monthly_expense_total,category,actual_savings,investment_amount\n"
    "2026-01-05,5000,1200,Food,800,500\n"
    "2026-01-20,2000,800,Travel,200,300\n"
    "2026-02-10,6000,1500,Food,1000,700\n"
    "2026-02-22,2500,900,Rent,400,200\n"
)


def test_load_uploaded_dataset_minimal_columns():
    df = fa.load_uploaded_dataset(io.StringIO(SAMPLE_MINIMAL_CSV))
    assert len(df) == 4
    assert fa.get_months(df) == ["2026-01", "2026-02"]
    assert fa.get_expense_categories(df) == ["Food", "Rent", "Travel"]

    monthly = fa.load_monthly_data(df)
    assert list(monthly.index) == ["2026-01", "2026-02"]
    assert monthly.loc["2026-01", "Income"] == pytest.approx(7000.0)
    assert monthly.loc["2026-01", "Food"] == pytest.approx(1200.0)
    assert monthly.loc["2026-01", "Travel"] == pytest.approx(800.0)
    assert monthly.loc["2026-01", "Rent"] == pytest.approx(0.0)

    categories = fa.get_expense_categories(df)
    summary = fa.monthly_summary(monthly.loc["2026-01"], categories=categories)
    assert summary["total_expenses"] == pytest.approx(2000.0)
    assert summary["remaining"] == pytest.approx(5000.0)

    ya = fa.yearly_analysis(df=monthly, months=fa.get_months(df), categories=categories)
    assert ya["yearly_total"] == pytest.approx(4400.0)

    stats = aa.descriptive_statistics_for_monthly_data(monthly, expense_categories=categories)
    assert stats["Expenses"]["count"] == 2
    corr = aa.correlation_pairs(monthly, expense_categories=categories)
    assert len(corr) == 4


def test_load_uploaded_dataset_rejects_missing_columns():
    bad_csv = "date,monthly_income\n2026-01-01,5000\n"
    with pytest.raises(ValueError, match="Missing required column"):
        fa.load_uploaded_dataset(io.StringIO(bad_csv))


def test_load_uploaded_dataset_rejects_empty_file():
    empty_csv = "date,monthly_income,monthly_expense_total,category,actual_savings,investment_amount\n"
    with pytest.raises(ValueError, match="empty"):
        fa.load_uploaded_dataset(io.StringIO(empty_csv))


def test_load_uploaded_dataset_rejects_invalid_date():
    bad_csv = (
        "date,monthly_income,monthly_expense_total,category,actual_savings,investment_amount\n"
        "not-a-date,5000,1200,Food,800,500\n"
    )
    with pytest.raises(ValueError, match="invalid or missing date"):
        fa.load_uploaded_dataset(io.StringIO(bad_csv))


def test_load_uploaded_dataset_rejects_invalid_numeric():
    bad_csv = (
        "date,monthly_income,monthly_expense_total,category,actual_savings,investment_amount\n"
        "2026-01-05,abc,1200,Food,800,500\n"
    )
    with pytest.raises(ValueError, match="monthly_income"):
        fa.load_uploaded_dataset(io.StringIO(bad_csv))


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_with_minimal_uploaded_dataset(page):
    src = fa.load_uploaded_dataset(io.StringIO(SAMPLE_MINIMAL_CSV))
    months = fa.get_months(src)
    categories = fa.get_expense_categories(src)
    monthly = fa.load_monthly_data(src)

    code = f"""
import streamlit as st
from views import (
    page_about, page_advanced_analysis, page_budget_optimization,
    page_dashboard, page_dataset_explorer, page_income_expenses, page_yearly_analysis,
)
PAGES = {{
    "1. Dashboard": page_dashboard.render,
    "2. Dataset Records": page_income_expenses.render,
    "3. Monthly & Yearly Matrix Analysis": page_yearly_analysis.render,
    "4. Dataset Expense Allocation": page_budget_optimization.render,
    "5. Dataset Explorer": page_dataset_explorer.render,
    "6. About": page_about.render,
    "7. Advanced Mathematical Analysis": page_advanced_analysis.render,
}}
PAGES[{page!r}]()
"""
    at = AppTest.from_string(code, default_timeout=90)
    at.session_state["source_data"] = src
    at.session_state["dataset_name"] = "custom.csv"
    at.session_state["expense_categories"] = categories
    at.session_state["months"] = months
    at.session_state["data"] = monthly
    at.session_state["data_source"] = "uploaded"
    at.session_state["active_month"] = months[0]
    at.run()
    assert not at.exception, f"{page} raised: {at.exception}"


SINGLE_MONTH_CSV = (
    "date,monthly_income,monthly_expense_total,category,actual_savings,investment_amount\n"
    "2026-03-01,4000,1000,Food,500,200\n"
    "2026-03-15,1000,600,Bills,100,100\n"
)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_with_single_month_dataset(page):
    src = fa.load_uploaded_dataset(io.StringIO(SINGLE_MONTH_CSV))
    months = fa.get_months(src)
    categories = fa.get_expense_categories(src)
    monthly = fa.load_monthly_data(src)

    code = f"""
from views import (
    page_about, page_advanced_analysis, page_budget_optimization,
    page_dashboard, page_dataset_explorer, page_income_expenses, page_yearly_analysis,
)
PAGES = {{
    "1. Dashboard": page_dashboard.render,
    "2. Dataset Records": page_income_expenses.render,
    "3. Monthly & Yearly Matrix Analysis": page_yearly_analysis.render,
    "4. Dataset Expense Allocation": page_budget_optimization.render,
    "5. Dataset Explorer": page_dataset_explorer.render,
    "6. About": page_about.render,
    "7. Advanced Mathematical Analysis": page_advanced_analysis.render,
}}
PAGES[{page!r}]()
"""
    at = AppTest.from_string(code, default_timeout=90)
    at.session_state["source_data"] = src
    at.session_state["dataset_name"] = "single_month.csv"
    at.session_state["expense_categories"] = categories
    at.session_state["months"] = months
    at.session_state["data"] = monthly
    at.session_state["data_source"] = "uploaded"
    at.session_state["active_month"] = months[0]
    at.run()
    assert not at.exception, f"{page} raised: {at.exception}"

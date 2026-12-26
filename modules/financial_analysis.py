"""
financial_analysis.py
---------------------
Everything that connects matrices to money:
  * sample data and monthly summaries
  * budget allocation with a percentage matrix  (matrix multiplication)
  * equation presets for the "Financial Equation Solver"
  * monthly / yearly analysis using matrices (NumPy)
"""
import os
from fractions import Fraction

import numpy as np
import pandas as pd

from modules.matrix_operations import fmt, multiply

# ----------------------------------------------------------------------------
# Constants and source dataset
# ----------------------------------------------------------------------------
DATASET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "personal_finance_tracker_dataset.txt")

DATASET_COLUMNS = [
    "date", "user_id", "monthly_income", "monthly_expense_total", "savings_rate",
    "budget_goal", "financial_scenario", "credit_score", "debt_to_income_ratio",
    "loan_payment", "investment_amount", "subscription_services", "emergency_fund",
    "transaction_count", "fraud_flag", "discretionary_spending", "essential_spending",
    "income_type", "rent_or_mortgage", "category", "cash_flow_status",
    "financial_advice_score", "financial_stress_level", "actual_savings", "savings_goal_met",
]


REQUIRED_ANALYSIS_COLUMNS = [
    "date", "monthly_income", "monthly_expense_total",
    "category", "actual_savings", "investment_amount",
]
NUMERIC_ANALYSIS_COLUMNS = [
    "monthly_income", "monthly_expense_total",
    "actual_savings", "investment_amount",
]


def load_source_dataset():
    """Load and validate the supplied personal-finance dataset."""
    df = pd.read_csv(DATASET_PATH, parse_dates=["date"])
    missing = set(DATASET_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"The personal-finance dataset is missing columns: {', '.join(sorted(missing))}")
    if df.empty or df[DATASET_COLUMNS].isna().any().any():
        raise ValueError("The personal-finance dataset is empty or contains missing values.")
    return df[DATASET_COLUMNS]


def load_uploaded_dataset(file_obj):
    """Load and validate a user-uploaded CSV/TXT personal-finance dataset."""
    try:
        df = pd.read_csv(file_obj)
    except Exception as error:
        raise ValueError(f"Could not read the uploaded file as CSV: {error}") from error

    df.columns = [str(col).strip() for col in df.columns]
    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    missing = [col for col in REQUIRED_ANALYSIS_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing)
            + ". Expected at least: " + ", ".join(REQUIRED_ANALYSIS_COLUMNS) + "."
        )

    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    if cleaned["date"].isna().any():
        bad_count = int(cleaned["date"].isna().sum())
        raise ValueError(f"The 'date' column contains {bad_count} invalid or missing date value(s).")

    cleaned["category"] = cleaned["category"].astype("string").str.strip()
    if cleaned["category"].isna().any() or (cleaned["category"] == "").any():
        raise ValueError("The 'category' column contains empty or missing values.")
    cleaned["category"] = cleaned["category"].astype(str)

    for col in NUMERIC_ANALYSIS_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[col].isna().any() or not np.isfinite(cleaned[col]).all():
            raise ValueError(f"The '{col}' column contains invalid, missing, or infinite numeric values.")

    if set(DATASET_COLUMNS).issubset(cleaned.columns):
        extra = [col for col in cleaned.columns if col not in DATASET_COLUMNS]
        return cleaned[DATASET_COLUMNS + extra]
    return cleaned


SOURCE_DATA = load_source_dataset()
EXPENSE_CATEGORIES = sorted(SOURCE_DATA["category"].unique().tolist())
MONTHS = sorted(SOURCE_DATA["date"].dt.to_period("M").astype(str).unique().tolist())
CATEGORY_LABELS = {
    "Income": "Monthly income",
    "Savings": "Actual savings",
    "Investment": "Investment amount",
    **{category: category for category in EXPENSE_CATEGORIES},
}
DATA_COLUMNS = ["Income"] + EXPENSE_CATEGORIES + ["Savings", "Investment"]


def get_expense_categories(source=None):
    """Return sorted unique expense categories from the given or default dataset."""
    source = SOURCE_DATA if source is None else source
    return sorted(source["category"].dropna().astype(str).unique().tolist())


def get_months(source=None):
    """Return sorted unique YYYY-MM periods from the given or default dataset."""
    source = SOURCE_DATA if source is None else source
    return sorted(pd.to_datetime(source["date"]).dt.to_period("M").astype(str).unique().tolist())


def get_category_labels(categories=None):
    """Build display labels for Income, Savings, Investment and expense categories."""
    categories = EXPENSE_CATEGORIES if categories is None else categories
    return {
        "Income": "Monthly income",
        "Savings": "Actual savings",
        "Investment": "Investment amount",
        **{category: category for category in categories},
    }


def load_monthly_data(source=None):
    """Aggregate source records by calendar month and their dataset category."""
    source = SOURCE_DATA if source is None else source
    records = source.copy()
    records["Month"] = pd.to_datetime(records["date"]).dt.to_period("M").astype(str)
    categories = sorted(records["category"].dropna().astype(str).unique().tolist())
    months = sorted(records["Month"].unique().tolist())
    data_columns = ["Income"] + categories + ["Savings", "Investment"]
    expenses = records.pivot_table(
        index="Month",
        columns="category",
        values="monthly_expense_total",
        aggfunc="sum",
        fill_value=0,
    )
    monthly = records.groupby("Month").agg(
        Income=("monthly_income", "sum"),
        Savings=("actual_savings", "sum"),
        Investment=("investment_amount", "sum"),
    )
    monthly = monthly.join(expenses, how="left")
    monthly = monthly.reindex(columns=data_columns, fill_value=0).reindex(months)
    monthly.index.name = "Month"
    return monthly.astype(float)


def source_records_for_month(month, source=None):
    """Return original dataset rows whose date falls in the given YYYY-MM period."""
    source = SOURCE_DATA if source is None else source
    dates = pd.to_datetime(source["date"])
    return source.loc[dates.dt.to_period("M").astype(str) == month].copy()


# ----------------------------------------------------------------------------
# Monthly summary (Modules 1, 2 and 8)
# ----------------------------------------------------------------------------
def monthly_summary(row, categories=None):
    """
    Calculate the key figures for one month.
      total expenses   = sum of all expense categories
      remaining        = income - total expenses       (money left after expenses)
      unallocated      = remaining - savings - investment
      savings %        = savings / income × 100   (expense and investment ratios likewise)
    """
    if categories is None:
        categories = [c for c in row.index if c not in ("Income", "Savings", "Investment")]
    income = float(row["Income"])
    expenses = {c: float(row[c]) for c in categories}
    total_expenses = sum(expenses.values())
    savings, investment = float(row["Savings"]), float(row["Investment"])
    remaining = income - total_expenses

    def percent(x):
        return x / income * 100 if income > 0 else 0.0

    return {"income": income, "expenses": expenses, "total_expenses": total_expenses,
            "savings": savings, "investment": investment, "remaining": remaining,
            "unallocated": remaining - savings - investment,
            "savings_pct": percent(savings), "expense_ratio": percent(total_expenses),
            "investment_ratio": percent(investment)}


def summary_table(df, categories=None):
    """One row per month: income, expenses, savings, investment, remaining."""
    rows = []
    for month in df.index:
        s = monthly_summary(df.loc[month], categories=categories)
        rows.append({"Month": month, "Income": s["income"], "Expenses": s["total_expenses"],
                     "Savings": s["savings"], "Investment": s["investment"],
                     "Remaining": s["remaining"], "Savings %": s["savings_pct"]})
    return pd.DataFrame(rows).set_index("Month")


# ----------------------------------------------------------------------------
# Module 8: budget allocation with a percentage matrix
# ----------------------------------------------------------------------------
ALLOCATION_NAMES = ["Emergency savings", "Long-term savings", "Investment allocation"]


def check_percentages(percentages):
    """Return (is_100, total). Uses exact fractions so 33.3 + 33.3 + 33.4 = 100 exactly."""
    if any(p < 0 for p in percentages):
        raise ValueError("Percentages cannot be negative.")
    total = sum((Fraction(str(p)) for p in percentages), Fraction(0))
    return total == 100, total


def allocate_budget(available, percentages):
    """
    Distribute `available` money using matrix multiplication:
        P  (3×1 column of percentages as fractions)   ×   A  (1×1 matrix [available])   =   R  (3×1)
    Returns (P, A, R, steps).
    """
    if available < 0:
        raise ValueError("The amount to distribute cannot be negative.")
    ok, total = check_percentages(percentages)
    if not ok:
        raise ValueError(f"The percentages add up to {fmt(total)}%, but they must total exactly 100%.")
    P = [[Fraction(str(p)) / 100] for p in percentages]
    A = [[Fraction(str(available))]]
    R, steps = multiply(P, A)
    return P, A, R, steps


def project_allocation(available, percentages, months):
    """
    Projection over several months:  P (3×1) × T (1×n) = 3×n matrix, where T = [1A, 2A, ..., nA]
    (the cumulative amount available after 1, 2, ..., n months).
    """
    ok, total = check_percentages(percentages)
    if not ok:
        raise ValueError(f"The percentages add up to {fmt(total)}%, not 100%.")
    P = np.array([[float(p) / 100] for p in percentages])             # 3×1
    T = np.array([[available * m for m in range(1, months + 1)]])     # 1×n
    return P, T, P @ T


# ----------------------------------------------------------------------------
# Module 9: realistic systems of financial equations  (AX = B)
# ----------------------------------------------------------------------------
EQUATION_PRESETS = {
    "Budget allocation (3 unknowns)": {
        "variables": ["x", "y", "z"],
        "meaning": ["Emergency savings", "Long-term savings", "Investment allocation"],
        "A": [[1, 1, 1], [1, -1, 0], [2, -1, -1]], "B": [15000, 1500, 3000],
        "story": "This independent equation example splits 15,000 units into three variables. The first "
                 "variable exceeds the second by 1,500 units, with one additional linear constraint."},
    "Food and transport (2 unknowns)": {
        "variables": ["x", "y"], "meaning": ["Food expense", "Transport expense"],
        "A": [[1, 1], [1, -2]], "B": [9000, 0],
        "story": "This independent equation example sets the sum of two variables to 9,000 units, with the "
                 "first variable twice the second."},
    "Rent and education (2 unknowns)": {
        "variables": ["x", "y"], "meaning": ["House rent", "Education expense"],
        "A": [[1, 1], [1, -1]], "B": [17000, 7000],
        "story": "This independent equation example sets the sum of two variables to 17,000 units, with the "
                 "first variable 7,000 units greater than the second."},
    "Singular example (no unique solution)": {
        "variables": ["x", "y"], "meaning": ["Food expense", "Transport expense"],
        "A": [[1, 2], [2, 4]], "B": [3000, 6000],
        "story": "The second rule is just the first rule doubled, so it adds no new information. "
                 "The coefficient matrix is singular."},
}


def equation_to_text(coefficients, rhs, names):
    """[1, -2] and ['x','y'] and 0  ->  'x − 2y = 0'."""
    parts = []
    for coef, name in zip(coefficients, names):
        coef = Fraction(str(coef))
        if coef == 0:
            continue
        magnitude = abs(coef)
        term = name if magnitude == 1 else f"{fmt(magnitude)}{name}"
        parts.append(("−" if coef < 0 else "+", term))
    if not parts:
        return f"0 = {fmt(Fraction(str(rhs)))}"
    text = ("−" if parts[0][0] == "−" else "") + parts[0][1]
    for sign, term in parts[1:]:
        text += f" {sign} {term}"
    return f"{text} = {fmt(Fraction(str(rhs)))}"


# ----------------------------------------------------------------------------
# Module 10: monthly and yearly analysis with matrices
# ----------------------------------------------------------------------------
def yearly_analysis(df, months, categories=None):
    """
    Represent the spending of the chosen months as an expense matrix E (months × categories)
    and use matrix multiplication to get totals.
        monthly totals    = E × 1ᶜ       (m×c times c×1 -> m×1)
        category totals   = 1ᵐ × E       (1×m times m×c -> 1×c)
        change matrix     = E[2..m] − E[1..m−1]
    """
    if categories is None:
        categories = [c for c in df.columns if c not in ("Income", "Savings", "Investment")]
    sub = df.loc[months]
    E = sub[categories].to_numpy(dtype=float)               # m × c
    income = sub[["Income"]].to_numpy(dtype=float)           # m × 1
    m, c = E.shape
    ones_c, ones_m = np.ones((c, 1)), np.ones((1, m))
    monthly_totals = E @ ones_c
    category_totals = ones_m @ E
    yearly_total = float((ones_m @ monthly_totals)[0, 0])
    return {"months": list(months), "E": E, "income": income,
            "monthly_totals": monthly_totals, "category_totals": category_totals,
            "yearly_total": yearly_total, "average": yearly_total / m,
            "left_over": income - monthly_totals,
            "entered_savings": sub[["Savings"]].to_numpy(dtype=float),
            "changes": E[1:] - E[:-1]}

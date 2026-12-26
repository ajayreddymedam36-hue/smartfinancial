"""Reusable descriptive statistics, regression and correlation calculations."""
from collections import Counter

import numpy as np
import pandas as pd

from modules import financial_analysis as fa


def _numeric_series(values, name, labels=None):
    series = pd.Series(values, dtype=float)
    if labels is not None:
        if len(labels) != len(series):
            raise ValueError("Labels and values must have the same length.")
        series.index = list(labels)
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        raise ValueError(f"{name} contains no valid numeric values.")
    return series


def _paired_numeric_series(x_values, y_values, x_name="x", y_name="y"):
    x_series = pd.Series(x_values, dtype=float).reset_index(drop=True)
    y_series = pd.Series(y_values, dtype=float).reset_index(drop=True)
    if len(x_series) != len(y_series):
        raise ValueError(f"{x_name} and {y_name} must contain the same number of values.")
    paired = pd.DataFrame({x_name: x_series, y_name: y_series})
    paired = paired.replace([np.inf, -np.inf], np.nan).dropna()
    if len(paired) < 2:
        raise ValueError(f"At least two valid {x_name}/{y_name} pairs are required.")
    return paired


def descriptive_statistics(values, labels=None):
    """Calculate population descriptive statistics for one numeric series."""
    series = _numeric_series(values, "Data", labels)

    array = series.to_numpy(dtype=float)
    mean = float(np.mean(array))
    median = float(np.median(array))
    deviations = array - mean
    variance = float(np.mean(deviations ** 2))
    standard_deviation = float(np.sqrt(variance))

    frequencies = Counter(float(value) for value in array)
    highest_frequency = max(frequencies.values())
    mode_values = sorted(
        value for value, count in frequencies.items()
        if count == highest_frequency and count > 1
    )

    minimum = float(np.min(array))
    maximum = float(np.max(array))
    return {
        "count": len(array),
        "sum": float(np.sum(array)),
        "mean": mean,
        "median": median,
        "mode_values": mode_values,
        "mode_count": highest_frequency if mode_values else 0,
        "variance": variance,
        "standard_deviation": standard_deviation,
        "minimum": minimum,
        "maximum": maximum,
        "range": maximum - minimum,
        "minimum_label": str(series.idxmin()),
        "maximum_label": str(series.idxmax()),
        "sorted_values": sorted(array.tolist()),
    }


def monthly_expenses(monthly_data, expense_categories=None):
    """Return monthly expense totals from the existing monthly aggregate."""
    categories = fa.EXPENSE_CATEGORIES if expense_categories is None else list(expense_categories)
    missing = set(categories) - set(monthly_data.columns)
    if missing:
        raise ValueError(
            "Monthly data is missing expense categories: "
            + ", ".join(sorted(missing))
        )
    expenses = monthly_data[categories].apply(
        pd.to_numeric, errors="coerce"
    ).sum(axis=1, min_count=1)
    return _numeric_series(expenses, "Monthly expenses")


def descriptive_statistics_for_monthly_data(monthly_data, expense_categories=None):
    """Calculate income, expense and savings statistics from monthly data."""
    required = {"Income", "Savings"}
    missing = required - set(monthly_data.columns)
    if missing:
        raise ValueError(
            "Monthly data is missing required columns: " + ", ".join(sorted(missing))
        )

    expenses = monthly_expenses(monthly_data, expense_categories=expense_categories)
    labels = list(monthly_data.index)
    return {
        "Income": descriptive_statistics(monthly_data["Income"], labels),
        "Expenses": descriptive_statistics(expenses, labels),
        "Savings": descriptive_statistics(monthly_data["Savings"], labels),
    }


def category_frequency(source_data):
    """Return source-category counts and the most frequent category or categories."""
    if "category" not in source_data.columns:
        raise ValueError("Source data does not contain the category column.")
    categories = source_data["category"].dropna().astype(str)
    if categories.empty:
        raise ValueError("Source data contains no category values.")

    counts = categories.value_counts()
    highest_frequency = int(counts.max())
    mode_categories = counts[counts == highest_frequency].index.tolist()
    return {
        "counts": counts.astype(int),
        "mode_categories": mode_categories,
        "mode_count": highest_frequency,
    }


def linear_regression(x_values, y_values):
    """Calculate simple linear regression y = mx + c with the direct formulas."""
    paired = _paired_numeric_series(x_values, y_values, "x", "y")
    x = paired["x"].to_numpy(dtype=float)
    y = paired["y"].to_numpy(dtype=float)
    n = len(x)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    x_deviation = x - x_mean
    y_deviation = y - y_mean
    xy_deviation = x_deviation * y_deviation
    x_deviation_squared = x_deviation ** 2
    y_deviation_squared = y_deviation ** 2
    numerator = float(np.sum(xy_deviation))
    x_sum_squares = float(np.sum(x_deviation_squared))
    if x_sum_squares <= 0:
        raise ValueError("The x values have zero variation, so the slope is undefined.")

    slope = numerator / x_sum_squares
    intercept = y_mean - slope * x_mean
    fitted = slope * x + intercept

    calculation_rows = pd.DataFrame({
        "x": x,
        "y": y,
        "x - x̄": x_deviation,
        "y - ȳ": y_deviation,
        "(x - x̄)(y - ȳ)": xy_deviation,
        "(x - x̄)²": x_deviation_squared,
        "Fitted y": fitted,
    })

    def predict(values):
        prediction_x = np.asarray(values, dtype=float)
        if prediction_x.ndim == 0:
            prediction_x = prediction_x.reshape(1)
        if not np.all(np.isfinite(prediction_x)):
            raise ValueError("Prediction x values must be finite numbers.")
        return slope * prediction_x + intercept

    return {
        "count": n,
        "x_mean": x_mean,
        "y_mean": y_mean,
        "numerator": numerator,
        "x_sum_squares": x_sum_squares,
        "y_sum_squares": float(np.sum(y_deviation_squared)),
        "slope": float(slope),
        "intercept": float(intercept),
        "fitted": fitted,
        "calculation_rows": calculation_rows,
        "predict": predict,
    }


def future_period_labels(periods, count):
    """Create consecutive future YYYY-MM labels after the last period."""
    if count < 1:
        raise ValueError("The future-period count must be at least one.")
    period_index = pd.PeriodIndex(periods, freq="M")
    if period_index.empty:
        raise ValueError("At least one historical period is required.")
    last_period = period_index[-1]
    return [str(last_period + offset) for offset in range(1, count + 1)]


def interpret_correlation(r):
    """Describe the direction and strength of a Pearson correlation."""
    absolute_r = abs(r)
    if absolute_r < 0.3:
        strength = "Weak"
    elif absolute_r < 0.7:
        strength = "Moderate"
    else:
        strength = "Strong"

    if r > 0:
        direction = "positive"
    elif r < 0:
        direction = "negative"
    else:
        direction = "no"
    return f"{strength} {direction} relationship"


def pearson_correlation(x_values, y_values, x_name="x", y_name="y"):
    """Calculate Pearson's r using the direct covariance formula."""
    paired = _paired_numeric_series(x_values, y_values, x_name, y_name)
    x = paired[x_name].to_numpy(dtype=float)
    y = paired[y_name].to_numpy(dtype=float)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    x_deviation = x - x_mean
    y_deviation = y - y_mean
    xy_deviation = x_deviation * y_deviation
    x_deviation_squared = x_deviation ** 2
    y_deviation_squared = y_deviation ** 2
    numerator = float(np.sum(xy_deviation))
    x_sum_squares = float(np.sum(x_deviation_squared))
    y_sum_squares = float(np.sum(y_deviation_squared))
    denominator = float(np.sqrt(x_sum_squares * y_sum_squares))
    if denominator <= 0:
        raise ValueError(
            "Correlation is undefined because one series has zero variation."
        )

    r = numerator / denominator
    calculation_rows = pd.DataFrame({
        x_name: x,
        y_name: y,
        f"{x_name} - x̄": x_deviation,
        f"{y_name} - ȳ": y_deviation,
        "(x - x̄)(y - ȳ)": xy_deviation,
        "(x - x̄)²": x_deviation_squared,
        "(y - ȳ)²": y_deviation_squared,
    })
    return {
        "count": len(x),
        "x_name": x_name,
        "y_name": y_name,
        "x_mean": x_mean,
        "y_mean": y_mean,
        "numerator": numerator,
        "x_sum_squares": x_sum_squares,
        "y_sum_squares": y_sum_squares,
        "denominator": denominator,
        "r": float(r),
        "interpretation": interpret_correlation(float(r)),
        "calculation_rows": calculation_rows,
    }


def correlation_pairs(monthly_data, expense_categories=None):
    """Calculate the four required dataset correlations."""
    required = {"Income", "Savings", "Investment"}
    missing = required - set(monthly_data.columns)
    if missing:
        raise ValueError(
            "Monthly data is missing required columns: " + ", ".join(sorted(missing))
        )

    expenses = monthly_expenses(monthly_data, expense_categories=expense_categories)
    return {
        "Monthly income and monthly expenses": pearson_correlation(
            monthly_data["Income"], expenses,
            "Monthly income", "Monthly expenses",
        ),
        "Monthly income and savings": pearson_correlation(
            monthly_data["Income"], monthly_data["Savings"],
            "Monthly income", "Savings",
        ),
        "Monthly expenses and savings": pearson_correlation(
            expenses, monthly_data["Savings"],
            "Monthly expenses", "Savings",
        ),
        "Monthly income and investments": pearson_correlation(
            monthly_data["Income"], monthly_data["Investment"],
            "Monthly income", "Investments",
        ),
    }

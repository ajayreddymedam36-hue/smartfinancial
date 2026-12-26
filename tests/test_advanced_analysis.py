import numpy as np
import pandas as pd
import pytest

from modules import advanced_analysis as aa
from modules import financial_analysis as fa


def test_descriptive_statistics_with_known_values():
    result = aa.descriptive_statistics([1, 2, 2, 3])
    assert result["count"] == 4
    assert result["mean"] == pytest.approx(2)
    assert result["median"] == pytest.approx(2)
    assert result["mode_values"] == [2]
    assert result["mode_count"] == 2
    assert result["variance"] == pytest.approx(0.5)
    assert result["standard_deviation"] == pytest.approx(np.sqrt(0.5))
    assert result["minimum"] == 1
    assert result["maximum"] == 3
    assert result["range"] == 2


def test_descriptive_statistics_drops_missing_values():
    result = aa.descriptive_statistics(
        [1, np.nan, 3, np.inf],
        labels=["A", "B", "C", "D"],
    )
    assert result["count"] == 2
    assert result["mean"] == 2
    assert result["minimum_label"] == "A"
    assert result["maximum_label"] == "C"


def test_category_mode_with_ties():
    source = pd.DataFrame({"category": ["Food", "Rent", "Food", "Rent", "Travel"]})
    result = aa.category_frequency(source)
    assert result["mode_categories"] == ["Food", "Rent"]
    assert result["mode_count"] == 2


def test_linear_regression_with_known_values():
    result = aa.linear_regression([1, 2, 3], [3, 5, 7])
    assert result["count"] == 3
    assert result["x_mean"] == pytest.approx(2)
    assert result["y_mean"] == pytest.approx(5)
    assert result["numerator"] == pytest.approx(4)
    assert result["x_sum_squares"] == pytest.approx(2)
    assert result["slope"] == pytest.approx(2)
    assert result["intercept"] == pytest.approx(1)
    assert np.allclose(result["fitted"], [3, 5, 7])
    assert np.allclose(result["predict"]([4, 5]), [9, 11])


def test_linear_regression_rejects_zero_x_variation():
    with pytest.raises(ValueError, match="zero variation"):
        aa.linear_regression([2, 2, 2], [3, 5, 7])


def test_pearson_correlation_with_known_values():
    positive = aa.pearson_correlation([1, 2, 3], [2, 4, 6])
    negative = aa.pearson_correlation([1, 2, 3], [6, 4, 2])
    assert positive["r"] == pytest.approx(1)
    assert positive["numerator"] == pytest.approx(4)
    assert positive["denominator"] == pytest.approx(4)
    assert negative["r"] == pytest.approx(-1)


def test_pearson_correlation_rejects_zero_variation():
    with pytest.raises(ValueError, match="zero variation"):
        aa.pearson_correlation([1, 2, 3], [4, 4, 4])


def test_future_period_labels():
    assert aa.future_period_labels(["2023-10", "2023-11"], 2) == [
        "2023-12",
        "2024-01",
    ]


def test_actual_dataset_advanced_results():
    monthly = fa.load_monthly_data()
    stats = aa.descriptive_statistics_for_monthly_data(monthly)
    expenses = aa.monthly_expenses(monthly)
    assert stats["Expenses"]["count"] == 58
    assert stats["Expenses"]["mean"] == pytest.approx(np.mean(expenses))
    assert stats["Expenses"]["variance"] == pytest.approx(np.var(expenses))
    assert stats["Expenses"]["standard_deviation"] == pytest.approx(np.std(expenses))

    correlations = aa.correlation_pairs(monthly)
    assert len(correlations) == 4
    assert correlations["Monthly income and monthly expenses"]["r"] > 0.9
    assert correlations["Monthly income and savings"]["r"] > 0.9


def test_insufficient_data_is_rejected():
    with pytest.raises(ValueError, match="At least two"):
        aa.linear_regression([1], [2])
    with pytest.raises(ValueError, match="At least two"):
        aa.pearson_correlation([1], [2])

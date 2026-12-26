"""Tests for the mathematics: every manual result is compared with NumPy.  Run:  python -m pytest -v"""
import random
from fractions import Fraction

import numpy as np
import pytest

from modules import determinants as dt
from modules import financial_analysis as fa
from modules import inverse_methods as inv
from modules import matrix_operations as mo
from modules.ui_helpers import format_inr

random.seed(7)


def random_matrix(n, low=-9, high=9):
    return [[random.randint(low, high) for _ in range(n)] for _ in range(n)]


def arr(M):
    return np.array(mo.to_float_list(M))


# ---------- Matrix operations ----------
@pytest.mark.parametrize("n", [2, 3, 4])
def test_basic_operations_match_numpy(n):
    for _ in range(20):
        a, b = random_matrix(n), random_matrix(n)
        A, B = mo.to_matrix(a), mo.to_matrix(b)
        assert np.allclose(arr(mo.add(A, B)[0]), np.array(a) + np.array(b))
        assert np.allclose(arr(mo.subtract(A, B)[0]), np.array(a) - np.array(b))
        assert np.allclose(arr(mo.multiply(A, B)[0]), np.array(a) @ np.array(b))
        assert np.allclose(arr(mo.transpose(A)[0]), np.array(a).T)
        assert np.allclose(arr(mo.scalar_multiply(Fraction(3, 2), A)[0]), 1.5 * np.array(a))


def test_multiplication_of_rectangular_matrices_and_errors():
    A = mo.to_matrix([[1, 2, 3], [4, 5, 6]])
    B = mo.to_matrix([[1], [1], [1]])
    assert mo.multiply(A, B)[0] == mo.to_matrix([[6], [15]])
    with pytest.raises(ValueError):
        mo.multiply(A, A)                      # 2x3 times 2x3 is impossible
    with pytest.raises(ValueError):
        mo.add(A, B)                           # different orders


def test_special_matrices_and_symmetry():
    assert mo.identity(3) == mo.to_matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert mo.zero_matrix(2, 3) == mo.to_matrix([[0, 0, 0], [0, 0, 0]])
    assert mo.is_symmetric(mo.to_matrix([[1, 2], [2, 5]]))[0] is True
    assert mo.is_symmetric(mo.to_matrix([[1, 2], [3, 5]]))[0] is False
    with pytest.raises(ValueError):
        mo.is_symmetric(mo.to_matrix([[1, 2, 3]]))


def test_matrix_properties():
    A, B = mo.to_matrix([[2, 1], [0, 3]]), mo.to_matrix([[1, 4], [5, 2]])
    results = {i["formula"]: i for i in mo.verify_properties(A, B, 3)}
    assert all(i["equal"] for i in results.values() if i["always_true"])
    assert results["AB = BA ?"]["equal"] is False


def test_invalid_numbers_rejected():
    with pytest.raises(ValueError):
        mo.to_fraction("abc")
    with pytest.raises(ValueError):
        mo.to_fraction(float("nan"))


# ---------- Determinants ----------
@pytest.mark.parametrize("n", [2, 3, 4])
def test_determinants_match_numpy(n):
    for _ in range(25):
        a = random_matrix(n)
        A = mo.to_matrix(a)
        expected = np.linalg.det(np.array(a, dtype=float))
        assert float(dt.determinant(A)) == pytest.approx(expected, abs=1e-6)
        assert float(dt.det_expansion(A)[0]) == pytest.approx(expected, abs=1e-6)
        assert float(dt.determinant_by_row_operations(A)[0]) == pytest.approx(expected, abs=1e-6)


def test_expansion_along_every_row_and_column_agrees():
    A = mo.to_matrix([[1, 1, 1], [1, -1, 0], [2, -1, -1]])
    for along in ("row", "column"):
        for k in range(3):
            assert dt.det_expansion(A, along, k)[0] == 3


def test_row_operations_with_row_swap_and_singular():
    assert dt.determinant_by_row_operations(mo.to_matrix([[0, 1], [1, 0]]))[0] == -1
    assert dt.determinant_by_row_operations(mo.to_matrix([[1, 2, 3], [2, 4, 6], [1, 0, 1]]))[0] == 0


def test_minor_and_cofactor():
    A = mo.to_matrix([[1, 1, 1], [1, -1, 0], [2, -1, -1]])
    assert dt.minor(A, 0, 0) == 1 and dt.cofactor(A, 1, 1) == -3 and dt.cofactor(A, 1, 2) == 3


def test_determinant_properties():
    A = mo.to_matrix([[1, 1, 1], [1, -1, 0], [2, -1, -1]])
    assert dt.property_row_swap(A, 0, 1)["holds"]
    assert dt.property_scale_row(A, 2, Fraction(4))["holds"]
    assert dt.property_add_multiple(A, 1, 0, Fraction(-5))["holds"]
    assert dt.property_identical_rows(A, 0, 2)["holds"]
    assert dt.property_identity(3)["holds"] and dt.property_transpose(A)["holds"]
    with pytest.raises(ValueError):
        dt.property_row_swap(A, 1, 1)


# ---------- Inverses ----------
@pytest.mark.parametrize("n", [2, 3, 4])
def test_both_inverse_methods_match_numpy(n):
    tested = 0
    while tested < 20:
        a = random_matrix(n)
        A = mo.to_matrix(a)
        if dt.determinant(A) == 0:
            assert inv.inverse_adjoint(A)["singular"] and inv.inverse_gauss_jordan(A)["singular"]
            continue
        adjoint, gauss = inv.inverse_adjoint(A), inv.inverse_gauss_jordan(A)
        assert adjoint["verified"] and gauss["verified"]
        assert adjoint["inverse"] == gauss["inverse"]
        assert np.allclose(arr(adjoint["inverse"]), np.linalg.inv(np.array(a, dtype=float)))
        tested += 1


def test_inverse_needing_row_swap():
    A = mo.to_matrix([[0, 1], [1, 0]])
    assert inv.inverse_gauss_jordan(A)["inverse"] == A


def test_singular_matrices_are_handled():
    for rows in ([[2, 4], [1, 2]], [[1, 2, 3], [2, 4, 6], [1, 0, 1]], [[0, 0], [0, 0]]):
        A = mo.to_matrix(rows)
        assert inv.inverse_adjoint(A)["singular"] and inv.inverse_adjoint(A)["inverse"] is None
        assert inv.inverse_gauss_jordan(A)["singular"]


def test_known_inverse_values():
    A = mo.to_matrix([[1, 1, 1], [1, -1, 0], [2, -1, -1]])
    result = inv.inverse_adjoint(A)
    assert result["det"] == 3
    assert result["adjoint"] == mo.to_matrix([[1, 0, 1], [1, -3, 1], [1, 3, -2]])
    assert result["inverse"][0][0] == Fraction(1, 3)


def test_solvers_budget_example():
    A = mo.to_matrix(fa.EQUATION_PRESETS["Budget allocation (3 unknowns)"]["A"])
    B = mo.to_matrix([[15000], [1500], [3000]])
    expected = mo.to_matrix([[6000], [4500], [4500]])
    assert inv.solve_by_inverse(A, B)["solution"] == expected
    assert inv.solve_gauss_jordan(A, B)["solution"] == expected
    assert np.allclose(np.linalg.solve(arr(A), arr(B)), arr(expected))


def test_singular_system_classification():
    A = mo.to_matrix([[1, 2], [2, 4]])
    assert inv.solve_by_inverse(A, mo.to_matrix([[3000], [6000]]))["singular"]
    assert "infinitely many" in inv.classify_singular_system(A, mo.to_matrix([[3000], [6000]]))
    assert "no solution" in inv.classify_singular_system(A, mo.to_matrix([[3000], [5000]]))


def test_non_square_rejected():
    with pytest.raises(ValueError):
        inv.inverse_adjoint(mo.to_matrix([[1, 2, 3], [4, 5, 6]]))
    with pytest.raises(ValueError):
        dt.det_expansion(mo.to_matrix([[1, 2, 3], [4, 5, 6]]))


# ---------- Finance ----------
def test_supplied_dataset_shape_and_monthly_summary():
    source = fa.load_source_dataset()
    assert source.shape == (3000, 25)
    assert list(source.columns) == fa.DATASET_COLUMNS
    monthly = fa.load_monthly_data(source)
    period = fa.MONTHS[0]
    source_rows = fa.source_records_for_month(period, source)
    summary = fa.monthly_summary(monthly.loc[period])
    assert summary["income"] == pytest.approx(source_rows["monthly_income"].sum())
    assert summary["total_expenses"] == pytest.approx(source_rows["monthly_expense_total"].sum())
    assert summary["savings"] == pytest.approx(source_rows["actual_savings"].sum())
    assert summary["investment"] == pytest.approx(source_rows["investment_amount"].sum())


def test_allocation_example_from_brief():
    P, A, R, _ = fa.allocate_budget(15000, [40, 30, 30])
    assert R == mo.to_matrix([[6000], [4500], [4500]])
    with pytest.raises(ValueError):
        fa.allocate_budget(15000, [40, 30, 20])
    with pytest.raises(ValueError):
        fa.allocate_budget(-1, [40, 30, 30])
    assert fa.check_percentages([33.3, 33.3, 33.4])[0] is True


def test_projection_and_yearly_analysis():
    _, _, projection = fa.project_allocation(15000, [40, 30, 30], 3)
    assert projection.shape == (3, 3) and projection[0, 2] == pytest.approx(18000)
    df = fa.load_monthly_data()
    r = fa.yearly_analysis(df, fa.MONTHS)
    expected_total = df[fa.EXPENSE_CATEGORIES].to_numpy().sum()
    assert r["yearly_total"] == pytest.approx(expected_total)
    assert r["average"] == pytest.approx(expected_total / len(fa.MONTHS))
    assert r["changes"].shape == (len(fa.MONTHS) - 1, len(fa.EXPENSE_CATEGORIES))
    assert r["monthly_totals"][0, 0] == pytest.approx(
        df.loc[fa.MONTHS[0], fa.EXPENSE_CATEGORIES].sum()
    )


def test_equation_text_and_currency():
    assert fa.equation_to_text([1, -2], 0, ["x", "y"]) == "x − 2y = 0"
    assert fa.equation_to_text([2, -1, -1], 3000, ["x", "y", "z"]) == "2x − y − z = 3000"
    assert format_inr(50000) == "₹50,000" and format_inr(1234567) == "₹12,34,567"
    assert format_inr(-2500) == "-₹2,500" and format_inr(999) == "₹999"

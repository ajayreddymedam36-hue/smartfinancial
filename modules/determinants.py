"""
determinants.py
---------------
Determinant calculations written by hand:
  * expansion along any row or column (minors and cofactors)
  * row-operation (triangularisation) method
  * demonstrations of the properties of determinants
"""
from fractions import Fraction

from modules.matrix_operations import (
    Step, copy_matrix, fmt, identity, multiply_matrices, paren, transpose_matrix, validate_square,
)


# ----------------------------------------------------------------------------
# Minors and cofactors
# ----------------------------------------------------------------------------
def submatrix(A, i, j):
    """Delete row i and column j (0-based) from A."""
    return [[A[r][c] for c in range(len(A)) if c != j] for r in range(len(A)) if r != i]


def determinant(A):
    """Exact determinant by expansion along the first row (recursive). No steps shown."""
    n = len(A)
    if n == 1:
        return A[0][0]
    if n == 2:
        return A[0][0] * A[1][1] - A[0][1] * A[1][0]
    total = Fraction(0)
    for j in range(n):
        total += (-1) ** j * A[0][j] * determinant(submatrix(A, 0, j))
    return total


def minor(A, i, j):
    """Minor M_ij = determinant of the matrix left after deleting row i and column j."""
    if len(A) == 1:
        return Fraction(1)
    return determinant(submatrix(A, i, j))


def cofactor(A, i, j):
    """Cofactor C_ij = (-1)^(i+j) × M_ij."""
    return (-1) ** (i + j) * minor(A, i, j)


def minors_matrix(A):
    return [[minor(A, i, j) for j in range(len(A))] for i in range(len(A))]


def cofactor_matrix(A):
    return [[cofactor(A, i, j) for j in range(len(A))] for i in range(len(A))]


def minor_text(i, j, sub, value):
    """A one-line explanation of how a minor was calculated."""
    name = f"M{i+1}{j+1}"
    if len(sub) == 1:
        return f"{name} = {fmt(value)}"
    if len(sub) == 2:
        a, b = sub[0]
        c, d = sub[1]
        return (f"{name} = {paren(a)}×{paren(d)} − {paren(b)}×{paren(c)} = "
                f"{fmt(a * d)} − {paren(b * c)} = {fmt(value)}")
    return f"{name} = {fmt(value)}"


# ----------------------------------------------------------------------------
# Method 1: expansion
# ----------------------------------------------------------------------------
def det_expansion(A, along="row", index=0):
    """
    Determinant by expansion along a row or column (0-based index).
    Returns (value, steps).
    """
    validate_square(A)
    n = len(A)
    steps = [Step("**Original matrix A:**", copy_matrix(A))]

    if n == 1:
        steps.append(Step(f"For a 1×1 matrix, det(A) = a11 = {fmt(A[0][0])}"))
        return A[0][0], steps

    if n == 2:
        a, b = A[0]
        c, d = A[1]
        value = a * d - b * c
        steps.append(Step("**Formula (2×2):**  det(A) = ad − bc"))
        steps.append(Step(f"det(A) = {paren(a)}×{paren(d)} − {paren(b)}×{paren(c)} = "
                         f"{fmt(a * d)} − {paren(b * c)} = **{fmt(value)}**"))
        return value, steps

    label = f"{along} {index + 1}"
    steps.append(Step(f"**Expansion along {label}:**  det(A) = Σ a_ij × C_ij,  where the cofactor "
                      f"C_ij = (−1)^(i+j) × M_ij  and M_ij is the minor."))
    terms = []
    for k in range(n):
        i, j = (index, k) if along == "row" else (k, index)
        a = A[i][j]
        sub = submatrix(A, i, j)
        m = determinant(sub)
        sign = (-1) ** (i + j)
        cof = sign * m
        terms.append(a * cof)
        steps.append(Step(f"**Element a{i+1}{j+1} = {fmt(a)}** — delete row {i+1} and column {j+1} "
                          f"to get the minor matrix:", sub))
        steps.append(Step(minor_text(i, j, sub, m)))
        sign_txt = "+" if sign > 0 else "−"
        steps.append(Step(f"C{i+1}{j+1} = (−1)^({i+1}+{j+1}) × M{i+1}{j+1} = ({sign_txt}1) × {paren(m)} = {fmt(cof)}"
                          f"   →   term = a{i+1}{j+1} × C{i+1}{j+1} = {paren(a)} × {paren(cof)} = {fmt(a * cof)}"))
    value = sum(terms, Fraction(0))
    steps.append(Step("det(A) = " + " + ".join(paren(t) for t in terms) + f" = **{fmt(value)}**"))
    return value, steps


# ----------------------------------------------------------------------------
# Method 2: row operations
# ----------------------------------------------------------------------------
def determinant_by_row_operations(A):
    """
    Reduce A to an upper-triangular matrix.
      * swapping two rows changes the sign of the determinant
      * Ri -> Ri - m·Rj does NOT change the determinant
    Then det(A) = (±1) × product of the diagonal entries.   Returns (value, steps).
    """
    validate_square(A)
    n = len(A)
    M = copy_matrix(A)
    sign = 1
    steps = [Step("**Goal:** reduce A to an upper-triangular matrix.  A row swap changes the sign of the "
                  "determinant; the operation Ri → Ri − m·Rj leaves the determinant unchanged. "
                  "Finally, det(A) = (±1) × (product of the diagonal entries)."),
             Step("**Starting matrix:**", copy_matrix(M))]

    for col in range(n):
        pivot_row = next((r for r in range(col, n) if M[r][col] != 0), None)
        if pivot_row is None:
            steps.append(Step(f"Column {col+1} has no non-zero entry on or below the diagonal, so a diagonal "
                              f"entry of the triangular matrix will be 0.  Therefore **det(A) = 0**."))
            return Fraction(0), steps
        if pivot_row != col:
            M[col], M[pivot_row] = M[pivot_row], M[col]
            sign = -sign
            steps.append(Step(f"R{col+1} ↔ R{pivot_row+1}  (rows interchanged → determinant changes sign; "
                              f"sign factor is now {'+1' if sign > 0 else '−1'})", copy_matrix(M)))
        for r in range(col + 1, n):
            if M[r][col] != 0:
                m = M[r][col] / M[col][col]
                M[r] = [M[r][c] - m * M[col][c] for c in range(n)]
                steps.append(Step(f"R{r+1} → R{r+1} − ({fmt(m)})·R{col+1}  (determinant unchanged)",
                                  copy_matrix(M)))

    diagonal = [M[i][i] for i in range(n)]
    product = Fraction(1)
    for d in diagonal:
        product *= d
    value = sign * product
    steps.append(Step("The matrix is now upper-triangular. Product of the diagonal entries = "
                      + " × ".join(paren(d) for d in diagonal) + f" = {fmt(product)}"))
    steps.append(Step(f"det(A) = ({'+1' if sign > 0 else '−1'}) × {paren(product)} = **{fmt(value)}**"))
    return value, steps


# ----------------------------------------------------------------------------
# Properties of determinants (each returns a dictionary describing the experiment)
# ----------------------------------------------------------------------------
def _property(name, rule, original, new, det_original, det_new, expected):
    return {"name": name, "rule": rule, "original": original, "new": new,
            "det_original": det_original, "det_new": det_new, "expected": expected,
            "holds": det_new == expected}


def property_row_swap(A, r1, r2):
    """Interchanging two rows changes the sign of the determinant."""
    if r1 == r2:
        raise ValueError("Choose two different rows.")
    B = copy_matrix(A)
    B[r1], B[r2] = B[r2], B[r1]
    before, after = determinant(A), determinant(B)
    return _property("Interchanging two rows changes the sign",
                     f"R{r1+1} ↔ R{r2+1}  ⇒  det(B) = −det(A)", A, B, before, after, -before)


def property_scale_row(A, r, k):
    """Multiplying one row by k multiplies the determinant by k."""
    B = copy_matrix(A)
    B[r] = [k * x for x in B[r]]
    before, after = determinant(A), determinant(B)
    return _property("Multiplying a row by a constant multiplies the determinant by it",
                     f"R{r+1} → {fmt(k)}·R{r+1}  ⇒  det(B) = {fmt(k)} × det(A)", A, B, before, after, k * before)


def property_add_multiple(A, target, source, k):
    """Adding a multiple of one row to another row does not change the determinant."""
    if target == source:
        raise ValueError("Choose two different rows.")
    B = copy_matrix(A)
    B[target] = [B[target][c] + k * B[source][c] for c in range(len(A))]
    before, after = determinant(A), determinant(B)
    return _property("Adding a multiple of one row to another row does not change the determinant",
                     f"R{target+1} → R{target+1} + ({fmt(k)})·R{source+1}  ⇒  det(B) = det(A)",
                     A, B, before, after, before)


def property_identical_rows(A, r1, r2):
    """A matrix with two identical rows has determinant zero."""
    if r1 == r2:
        raise ValueError("Choose two different rows.")
    B = copy_matrix(A)
    B[r2] = B[r1][:]
    return _property("Two identical rows give determinant zero",
                     f"Make R{r2+1} equal to R{r1+1}  ⇒  det(B) = 0", A, B, determinant(A), determinant(B), Fraction(0))


def property_identity(n):
    """The determinant of the identity matrix is 1."""
    I = identity(n)
    return _property("The determinant of an identity matrix is 1", f"det(I) = 1  (I is {n}×{n})",
                     I, I, determinant(I), determinant(I), Fraction(1))


def property_transpose(A):
    """det(Aᵀ) = det(A)."""
    T = transpose_matrix(A)
    return _property("Transposing does not change the determinant", "det(Aᵀ) = det(A)",
                     A, T, determinant(A), determinant(T), determinant(A))

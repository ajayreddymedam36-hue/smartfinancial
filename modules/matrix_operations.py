"""
matrix_operations.py
--------------------
Matrix creation and matrix operations written by hand (NOT with NumPy) so that
every step of the calculation can be shown to the student.

All numbers are stored as Python `Fraction` objects, so answers are exact:
1/3 stays 1/3 instead of becoming 0.3333333.  A matrix is simply a list of
rows, e.g.  [[1, 2], [3, 4]].
"""
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional


@dataclass
class Step:
    """One line of a worked solution: some text and (optionally) a matrix."""
    text: str
    matrix: Optional[list] = None
    split: Optional[int] = None   # draw a vertical bar after this many columns -> [A | I]


# ----------------------------------------------------------------------------
# Basic helpers
# ----------------------------------------------------------------------------
def to_fraction(value):
    """Convert a number (int, float, str) to an exact Fraction."""
    if isinstance(value, Fraction):
        return value
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"'{value}' is not a valid number.")


def to_matrix(rows):
    """Convert a list of lists of numbers into a matrix of Fractions."""
    return [[to_fraction(v) for v in row] for row in rows]


def to_float_list(A):
    """Matrix of Fractions -> list of lists of floats (used to compare with NumPy)."""
    return [[float(v) for v in row] for row in A]


def copy_matrix(A):
    return [row[:] for row in A]


def shape(A):
    return len(A), len(A[0])


def validate_matrix(A, name="A"):
    if not A or not A[0]:
        raise ValueError(f"Matrix {name} is empty.")
    width = len(A[0])
    if any(len(row) != width for row in A):
        raise ValueError(f"Matrix {name} must be rectangular (every row needs the same number of entries).")


def validate_square(A, name="A"):
    validate_matrix(A, name)
    if len(A) != len(A[0]):
        raise ValueError(f"Matrix {name} must be square (rows = columns). It is {len(A)} × {len(A[0])}.")


def fmt(x):
    """Fraction -> text: 3, -2, 5/3."""
    x = to_fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def paren(x):
    """Like fmt(), but puts negative numbers in brackets:  (-4)."""
    x = to_fraction(x)
    return f"({fmt(x)})" if x < 0 else fmt(x)


def fmt_decimal(x, digits=4):
    """Fraction -> rounded decimal text (e.g. 0.3333)."""
    value = round(float(x), digits) + 0.0     # "+ 0.0" turns -0.0 into 0.0
    return f"{value:g}"


# ----------------------------------------------------------------------------
# Special matrices
# ----------------------------------------------------------------------------
def identity(n):
    """Identity matrix I_n : 1 on the main diagonal, 0 elsewhere."""
    return [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]


def zero_matrix(rows, cols):
    """Zero (null) matrix O of order rows × cols."""
    return [[Fraction(0) for _ in range(cols)] for _ in range(rows)]


def create_matrix(rows, cols, values=None):
    """Create a rows × cols matrix from a flat list (row by row) or a zero matrix."""
    if rows < 1 or cols < 1:
        raise ValueError("A matrix needs at least 1 row and 1 column.")
    if values is None:
        return zero_matrix(rows, cols)
    if len(values) != rows * cols:
        raise ValueError(f"Expected {rows * cols} values but got {len(values)}.")
    return [[to_fraction(values[i * cols + j]) for j in range(cols)] for i in range(rows)]


def matrix_types(A):
    """List the special names that apply to a matrix."""
    r, c = shape(A)
    kinds = []
    if r == c:
        kinds.append("Square matrix")
    if r == 1:
        kinds.append("Row matrix")
    if c == 1:
        kinds.append("Column matrix")
    if all(x == 0 for row in A for x in row):
        kinds.append("Zero matrix")
    if r == c:
        if all(A[i][j] == 0 for i in range(r) for j in range(c) if i != j):
            kinds.append("Diagonal matrix")
        if A == identity(r):
            kinds.append("Identity matrix")
        if A == transpose_matrix(A):
            kinds.append("Symmetric matrix")
    return kinds


# ----------------------------------------------------------------------------
# Plain operations (no steps) - used inside other calculations
# ----------------------------------------------------------------------------
def add_matrices(A, B):
    if shape(A) != shape(B):
        raise ValueError("Addition/subtraction needs two matrices of the same order.")
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def subtract_matrices(A, B):
    if shape(A) != shape(B):
        raise ValueError("Addition/subtraction needs two matrices of the same order.")
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def scale_matrix(k, A):
    k = to_fraction(k)
    return [[k * x for x in row] for row in A]


def transpose_matrix(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def multiply_matrices(A, B):
    if len(A[0]) != len(B):
        raise ValueError(
            f"Cannot multiply: A is {len(A)}×{len(A[0])} and B is {len(B)}×{len(B[0])}. "
            "The number of columns of A must equal the number of rows of B.")
    return [[sum((A[i][k] * B[k][j] for k in range(len(B))), Fraction(0))
             for j in range(len(B[0]))] for i in range(len(A))]


# ----------------------------------------------------------------------------
# Operations WITH step-by-step working   ->  return (result, steps)
# ----------------------------------------------------------------------------
def add(A, B):
    """Matrix addition: C = A + B, where c_ij = a_ij + b_ij."""
    validate_matrix(A, "A"); validate_matrix(B, "B")
    if shape(A) != shape(B):
        raise ValueError(f"Addition needs matrices of the same order. A is {len(A)}×{len(A[0])}, "
                         f"B is {len(B)}×{len(B[0])}.")
    steps = [Step("**Rule:** add the entries in the same position:  c_ij = a_ij + b_ij")]
    C = []
    for i in range(len(A)):
        row = []
        for j in range(len(A[0])):
            value = A[i][j] + B[i][j]
            row.append(value)
            steps.append(Step(f"c{i+1}{j+1} = {fmt(A[i][j])} + {paren(B[i][j])} = {fmt(value)}"))
        C.append(row)
    steps.append(Step("**Result:**  C = A + B", C))
    return C, steps


def subtract(A, B):
    """Matrix subtraction: C = A - B, where c_ij = a_ij - b_ij."""
    validate_matrix(A, "A"); validate_matrix(B, "B")
    if shape(A) != shape(B):
        raise ValueError(f"Subtraction needs matrices of the same order. A is {len(A)}×{len(A[0])}, "
                         f"B is {len(B)}×{len(B[0])}.")
    steps = [Step("**Rule:** subtract the entries in the same position:  c_ij = a_ij − b_ij")]
    C = []
    for i in range(len(A)):
        row = []
        for j in range(len(A[0])):
            value = A[i][j] - B[i][j]
            row.append(value)
            steps.append(Step(f"c{i+1}{j+1} = {fmt(A[i][j])} − {paren(B[i][j])} = {fmt(value)}"))
        C.append(row)
    steps.append(Step("**Result:**  C = A − B", C))
    return C, steps


def scalar_multiply(k, A):
    """Scalar multiplication: every entry of A is multiplied by k."""
    validate_matrix(A, "A")
    k = to_fraction(k)
    steps = [Step(f"**Rule:** multiply every entry by the scalar k = {fmt(k)}:  b_ij = k × a_ij")]
    B = []
    for i in range(len(A)):
        row = []
        for j in range(len(A[0])):
            value = k * A[i][j]
            row.append(value)
            steps.append(Step(f"b{i+1}{j+1} = {paren(k)} × {paren(A[i][j])} = {fmt(value)}"))
        B.append(row)
    steps.append(Step("**Result:**  B = kA", B))
    return B, steps


def multiply(A, B):
    """Matrix multiplication: c_ij = a_i1·b_1j + a_i2·b_2j + ... (row i of A with column j of B)."""
    validate_matrix(A, "A"); validate_matrix(B, "B")
    if len(A[0]) != len(B):
        raise ValueError(f"Multiplication is not possible: A is {len(A)}×{len(A[0])} and B is "
                         f"{len(B)}×{len(B[0])}. The number of columns of A ({len(A[0])}) must equal "
                         f"the number of rows of B ({len(B)}).")
    steps = [Step(f"**Rule:** A is {len(A)}×{len(A[0])} and B is {len(B)}×{len(B[0])}, so AB is "
                  f"{len(A)}×{len(B[0])}.  c_ij = a_i1 b_1j + a_i2 b_2j + … (row i of A × column j of B)")]
    C = []
    for i in range(len(A)):
        row = []
        for j in range(len(B[0])):
            products = [A[i][k] * B[k][j] for k in range(len(B))]
            value = sum(products, Fraction(0))
            row.append(value)
            working = " + ".join(f"{paren(A[i][k])}×{paren(B[k][j])}" for k in range(len(B)))
            values = " + ".join(paren(p) for p in products)
            steps.append(Step(f"c{i+1}{j+1} = {working} = {values} = {fmt(value)}"))
        C.append(row)
    steps.append(Step("**Result:**  C = AB", C))
    return C, steps


def transpose(A):
    """Transpose: rows become columns, (Aᵀ)_ij = a_ji."""
    validate_matrix(A, "A")
    steps = [Step("**Rule:** row i of A becomes column i of Aᵀ,  (Aᵀ)_ij = a_ji")]
    for i in range(len(A)):
        steps.append(Step(f"Row {i+1} of A = ({', '.join(fmt(x) for x in A[i])})  →  column {i+1} of Aᵀ"))
    T = transpose_matrix(A)
    steps.append(Step(f"**Result:**  Aᵀ is {len(T)}×{len(T[0])}", T))
    return T, steps


def is_symmetric(A):
    """A matrix is symmetric when A = Aᵀ (a_ij = a_ji).  Returns (True/False, steps)."""
    validate_matrix(A, "A")
    if len(A) != len(A[0]):
        raise ValueError("Only a square matrix can be symmetric.")
    n = len(A)
    steps = [Step("**Rule:** A is symmetric if A = Aᵀ, i.e. a_ij = a_ji for every pair (i, j).")]
    T = transpose_matrix(A)
    steps.append(Step("Transpose of A:", T))
    symmetric = True
    for i in range(n):
        for j in range(i + 1, n):
            same = A[i][j] == A[j][i]
            symmetric = symmetric and same
            mark = "✔ equal" if same else "✘ NOT equal"
            steps.append(Step(f"a{i+1}{j+1} = {fmt(A[i][j])},  a{j+1}{i+1} = {fmt(A[j][i])}  →  {mark}"))
    steps.append(Step("**Conclusion:** A = Aᵀ, so the matrix **is symmetric**." if symmetric
                      else "**Conclusion:** A ≠ Aᵀ, so the matrix is **not symmetric**."))
    return symmetric, steps


def verify_properties(A, B, k):
    """Check standard matrix properties on two square matrices of the same order."""
    validate_square(A, "A"); validate_square(B, "B")
    if shape(A) != shape(B):
        raise ValueError("A and B must be square matrices of the same order.")
    k = to_fraction(k)
    I = identity(len(A))
    AB, BA = multiply_matrices(A, B), multiply_matrices(B, A)
    items = []

    def add_item(name, formula, lhs, rhs, always_true):
        items.append({"name": name, "formula": formula, "lhs": lhs, "rhs": rhs,
                      "equal": lhs == rhs, "always_true": always_true})

    add_item("Commutative law of addition", "A + B = B + A",
             add_matrices(A, B), add_matrices(B, A), True)
    add_item("Distributive law (scalar)", "k(A + B) = kA + kB",
             scale_matrix(k, add_matrices(A, B)), add_matrices(scale_matrix(k, A), scale_matrix(k, B)), True)
    add_item("Identity matrix", "A·I = A", multiply_matrices(A, I), A, True)
    add_item("Associative law of multiplication", "A(BA) = (AB)A",
             multiply_matrices(A, BA), multiply_matrices(AB, A), True)
    add_item("Reversal law of transpose", "(AB)ᵀ = BᵀAᵀ",
             transpose_matrix(AB), multiply_matrices(transpose_matrix(B), transpose_matrix(A)), True)
    add_item("Multiplication is NOT commutative in general", "AB = BA ?", AB, BA, False)
    return items

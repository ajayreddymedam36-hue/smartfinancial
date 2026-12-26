"""
inverse_methods.py
------------------
Matrix inverse by two hand-written methods (NumPy's inv() is NOT used here):
  1. Adjoint method        A⁻¹ = adj(A) / det(A)
  2. Gauss-Jordan method   [A | I]  →  [I | A⁻¹]
and two solvers for simultaneous equations AX = B built on top of them.
"""
from fractions import Fraction

from modules.determinants import (
    cofactor_matrix, det_expansion, minor_text, minors_matrix, submatrix,
)
from modules.matrix_operations import (
    Step, copy_matrix, fmt, identity, multiply, multiply_matrices, paren,
    scale_matrix, transpose_matrix, validate_matrix, validate_square,
)


# ----------------------------------------------------------------------------
# Method 1: adjoint
# ----------------------------------------------------------------------------
def inverse_adjoint(A):
    """
    Inverse using A⁻¹ = adj(A) / det(A).
    Returns a dictionary with every intermediate result and a list of Steps.
    """
    validate_square(A)
    n = len(A)
    steps = []
    out = {"singular": False, "det": None, "minors": None, "cofactors": None, "adjoint": None,
           "inverse": None, "product": None, "verified": False, "steps": steps}

    steps.append(Step("**Formula:**  A⁻¹ = adj(A) / det(A),  where adj(A) = (cofactor matrix)ᵀ"))
    steps.append(Step("### Step 1 – Determinant of A"))
    d, det_steps = det_expansion(A)
    steps.extend(det_steps)
    out["det"] = d

    if d == 0:
        out["singular"] = True
        steps.append(Step("det(A) = 0, so A is a **singular matrix**. The formula A⁻¹ = adj(A)/det(A) would "
                          "require division by zero, which is undefined. Hence **A⁻¹ does not exist**."))
        return out
    steps.append(Step(f"det(A) = {fmt(d)} ≠ 0, so A is non-singular and the inverse exists."))

    steps.append(Step("### Step 2 – Minors  (delete row i and column j, then take the determinant)"))
    M = minors_matrix(A)
    if n > 1:
        for i in range(n):
            for j in range(n):
                steps.append(Step(minor_text(i, j, submatrix(A, i, j), M[i][j])))
    steps.append(Step("**Matrix of minors:**", M))

    steps.append(Step("### Step 3 – Cofactors  (C_ij = (−1)^(i+j) × M_ij)"))
    C = cofactor_matrix(A)
    for i in range(n):
        for j in range(n):
            sign = "+" if (i + j) % 2 == 0 else "−"
            steps.append(Step(f"C{i+1}{j+1} = ({sign}1) × {paren(M[i][j])} = {fmt(C[i][j])}"))

    steps.append(Step("### Step 4 – Cofactor matrix", C))
    adj = transpose_matrix(C)
    steps.append(Step("### Step 5 – Adjoint = transpose of the cofactor matrix:  adj(A) = Cᵀ", adj))
    inv = scale_matrix(Fraction(1) / d, adj)
    steps.append(Step(f"### Step 6 – Inverse:  A⁻¹ = (1/{paren(d)}) × adj(A)", inv))

    product = multiply_matrices(A, inv)
    verified = product == identity(n)
    steps.append(Step("### Step 7 – Verification:  A × A⁻¹ =", product))
    steps.append(Step("A × A⁻¹ = I ✔  The inverse is correct." if verified
                      else "A × A⁻¹ ≠ I ✘  Something went wrong."))
    out.update(minors=M, cofactors=C, adjoint=adj, inverse=inv, product=product, verified=verified)
    return out


# ----------------------------------------------------------------------------
# Method 2: Gauss-Jordan elimination
# ----------------------------------------------------------------------------
def inverse_gauss_jordan(A):
    """
    Inverse by row-reducing the augmented matrix [A | I] to [I | A⁻¹].
    Returns a dictionary with the inverse, verification and a list of Steps.
    """
    validate_square(A)
    n = len(A)
    steps = []
    out = {"singular": False, "inverse": None, "product": None, "verified": False,
           "operations": 0, "steps": steps}

    I = identity(n)
    M = [A[i][:] + I[i][:] for i in range(n)]            # augmented matrix [A | I]
    steps.append(Step("**Elementary row operations** are applied to the augmented matrix [A | I] until the "
                      "left half becomes the identity matrix.  Then the right half is A⁻¹."))
    steps.append(Step("**Initial augmented matrix [A | I]:**", copy_matrix(M), split=n))

    for col in range(n):
        # 1. find a pivot (non-zero entry) in this column, on or below the diagonal
        pivot_row = next((r for r in range(col, n) if M[r][col] != 0), None)
        if pivot_row is None:
            out["singular"] = True
            steps.append(Step(f"Column {col+1} has no non-zero pivot available, so the left half can never "
                              f"become the identity matrix. A is **singular (det A = 0)** and **A⁻¹ does not exist**."))
            return out
        if pivot_row != col:
            M[col], M[pivot_row] = M[pivot_row], M[col]
            out["operations"] += 1
            steps.append(Step(f"R{col+1} ↔ R{pivot_row+1}  (bring a non-zero pivot to the diagonal)",
                              copy_matrix(M), split=n))
        # 2. make the pivot equal to 1
        pivot = M[col][col]
        if pivot != 1:
            M[col] = [x / pivot for x in M[col]]
            out["operations"] += 1
            steps.append(Step(f"R{col+1} → R{col+1} ÷ {paren(pivot)}  (make the pivot 1)", copy_matrix(M), split=n))
        # 3. make every other entry in this column 0
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [M[r][c] - factor * M[col][c] for c in range(2 * n)]
                out["operations"] += 1
                steps.append(Step(f"R{r+1} → R{r+1} − ({fmt(factor)})·R{col+1}  (make the entry in column "
                                  f"{col+1} zero)", copy_matrix(M), split=n))

    inv = [row[n:] for row in M]
    product = multiply_matrices(A, inv)
    verified = product == I
    steps.append(Step("**Final matrix [I | A⁻¹]:**", copy_matrix(M), split=n))
    steps.append(Step("**Inverse matrix A⁻¹ (right half):**", inv))
    steps.append(Step("**Verification:**  A × A⁻¹ =", product))
    steps.append(Step("A × A⁻¹ = I ✔  The inverse is correct." if verified else "A × A⁻¹ ≠ I ✘"))
    out.update(inverse=inv, product=product, verified=verified)
    return out


# ----------------------------------------------------------------------------
# Rank (used to explain what happens when A is singular)
# ----------------------------------------------------------------------------
def rank(M):
    """Rank of a matrix = number of non-zero rows after row reduction."""
    M = copy_matrix(M)
    rows, cols = len(M), len(M[0])
    r = 0
    for c in range(cols):
        pivot = next((i for i in range(r, rows) if M[i][c] != 0), None)
        if pivot is None:
            continue
        M[r], M[pivot] = M[pivot], M[r]
        for i in range(r + 1, rows):
            f = M[i][c] / M[r][c]
            M[i] = [M[i][k] - f * M[r][k] for k in range(cols)]
        r += 1
        if r == rows:
            break
    return r


def classify_singular_system(A, B):
    """For a singular A: does AX = B have no solution or infinitely many?"""
    augmented = [A[i][:] + B[i][:] for i in range(len(A))]
    if rank(A) < rank(augmented):
        return "no solution (the equations contradict each other)"
    return "infinitely many solutions (at least one equation repeats information already given)"


# ----------------------------------------------------------------------------
# Solving AX = B
# ----------------------------------------------------------------------------
def solve_by_inverse(A, B):
    """Solve AX = B using X = A⁻¹ B (inverse found by the adjoint method)."""
    validate_square(A)
    validate_matrix(B, "B")
    if len(B) != len(A) or len(B[0]) != 1:
        raise ValueError("B must be a column matrix with one entry for every equation.")
    result = inverse_adjoint(A)
    steps = [Step("**Matrix form:**  AX = B   ⇒   X = A⁻¹B   (possible only when det(A) ≠ 0)")]
    steps.extend(result["steps"])
    out = {"singular": result["singular"], "det": result["det"], "inverse": result["inverse"],
           "solution": None, "steps": steps}
    if result["singular"]:
        return out
    X, mult_steps = multiply(result["inverse"], B)
    steps.append(Step("### Step 8 – Solution  X = A⁻¹ B"))
    steps.extend(mult_steps)
    out["solution"] = X
    return out


def solve_gauss_jordan(A, B):
    """Solve AX = B by reducing the augmented matrix [A | B] to [I | X]."""
    validate_square(A)
    validate_matrix(B, "B")
    if len(B) != len(A) or len(B[0]) != 1:
        raise ValueError("B must be a column matrix with one entry for every equation.")
    n = len(A)
    M = [A[i][:] + B[i][:] for i in range(n)]
    steps = [Step("Write the **augmented matrix [A | B]** and apply row operations until the left side "
                  "becomes the identity matrix. The right column is then the solution X."),
             Step("**Initial augmented matrix:**", copy_matrix(M), split=n)]
    out = {"singular": False, "solution": None, "steps": steps}

    for col in range(n):
        pivot_row = next((r for r in range(col, n) if M[r][col] != 0), None)
        if pivot_row is None:
            out["singular"] = True
            steps.append(Step(f"No pivot is available in column {col+1}: A is singular, so there is no unique "
                              f"solution."))
            return out
        if pivot_row != col:
            M[col], M[pivot_row] = M[pivot_row], M[col]
            steps.append(Step(f"R{col+1} ↔ R{pivot_row+1}", copy_matrix(M), split=n))
        pivot = M[col][col]
        if pivot != 1:
            M[col] = [x / pivot for x in M[col]]
            steps.append(Step(f"R{col+1} → R{col+1} ÷ {paren(pivot)}", copy_matrix(M), split=n))
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [M[r][c] - factor * M[col][c] for c in range(n + 1)]
                steps.append(Step(f"R{r+1} → R{r+1} − ({fmt(factor)})·R{col+1}", copy_matrix(M), split=n))

    X = [[M[i][n]] for i in range(n)]
    steps.append(Step("**Final matrix [I | X]:**", copy_matrix(M), split=n))
    steps.append(Step("**Solution X (last column):**", X))
    out["solution"] = X
    return out

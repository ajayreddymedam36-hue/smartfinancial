"""Small helpers shared by all pages: colours, ₹ formatting, LaTeX matrices, matrix input grids."""
import inspect
from fractions import Fraction

import numpy as np
import streamlit as st

from modules.matrix_operations import fmt_decimal, to_float_list, to_matrix

DARK_BLUE = "#0B2A5B"
MID_BLUE = "#1E6FD9"
LIGHT_BLUE = "#E8F3FF"
GREEN = "#1B9E4B"
RED = "#D32F2F"
TEAL = "#00897B"
GREY = "#90A4AE"


# ----------------------------------------------------------------------------
# Currency and cards
# ----------------------------------------------------------------------------
def format_inr(amount, decimals=0):
    """Indian digit grouping:  1234567 -> ₹12,34,567"""
    sign = "-" if amount < 0 else ""
    text = f"{abs(round(amount, decimals)):.{decimals}f}"
    whole, _, fraction = text.partition(".")
    if len(whole) > 3:
        last3, rest = whole[-3:], whole[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        whole = ",".join(groups + [last3])
    return f"{sign}₹{whole}" + (f".{fraction}" if decimals else "")


def format_number(amount, decimals=2):
    """Format a dataset amount without assuming a currency."""
    return f"{amount:,.{decimals}f}"


def kind_for(amount):
    """Green for zero/positive money, red for negative."""
    return "positive" if amount >= 0 else "negative"


def metric_card(label, value, kind="neutral", note=""):
    color = {"positive": GREEN, "negative": RED, "neutral": MID_BLUE}[kind]
    st.markdown(
        f'<div class="metric-card" style="border-left-color:{color};"><div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{color};">{value}</div>'
        f'<div class="metric-note">{note}</div></div>', unsafe_allow_html=True)


def status_badge(ok, good="Verification PASSED", bad="Verification FAILED"):
    (st.success if ok else st.error)(("✅ " + good) if ok else ("❌ " + bad))


# ----------------------------------------------------------------------------
# LaTeX rendering of matrices
# ----------------------------------------------------------------------------
def cell_latex(x):
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    sign = "-" if x < 0 else ""
    return f"{sign}\\frac{{{abs(x.numerator)}}}{{{x.denominator}}}"


def latex_matrix(M, split=None, cell=cell_latex):
    """Matrix of numbers -> LaTeX.  `split` draws the bar of an augmented matrix [A | I]."""
    body = r" \\ ".join(" & ".join(cell(x) for x in row) for row in M)
    if split:
        cols = len(M[0])
        return r"\left[\begin{array}{" + "c" * split + "|" + "c" * (cols - split) + "}" + body + r"\end{array}\right]"
    return r"\begin{bmatrix}" + body + r"\end{bmatrix}"


def latex_matrix_decimal(M, digits=2):
    return latex_matrix(M, cell=lambda x: fmt_decimal(x, digits))


def show_matrix(name, M, split=None):
    st.latex((f"{name} = " if name else "") + latex_matrix(M, split))


def show_steps(steps):
    """Print a list of Step objects (text + optional matrix)."""
    for step in steps:
        if step.text:
            st.markdown(step.text)
        if step.matrix is not None:
            st.latex(latex_matrix(step.matrix, step.split))


def show_source(function, title="🐍 Python implementation (the code that did this calculation)"):
    with st.expander(title):
        st.code(inspect.getsource(function), language="python")


def theory_box(definition, formula, example, expanded=False, title="📘 Definition, formula and financial example"):
    with st.expander(title, expanded=expanded):
        st.markdown(f"**Definition.** {definition}")
        st.markdown(f"**Formula.** {formula}")
        st.markdown(f"**Financial example.** {example}")


# ----------------------------------------------------------------------------
# Matrix input grid
# ----------------------------------------------------------------------------
def matrix_input(label, rows, cols, default=None, key="m"):
    """A grid of number boxes.  Returns the matrix as Fractions."""
    st.markdown(f"**{label}**  ({rows}×{cols})")
    values = []
    for i in range(rows):
        columns = st.columns(cols)
        row = []
        for j in range(cols):
            start = 0.0
            if default is not None and i < len(default) and j < len(default[0]):
                start = float(default[i][j])
            row.append(columns[j].number_input(
                f"{label}[{i + 1},{j + 1}]", value=start, step=1.0, format="%.10g",
                key=f"{key}_{rows}x{cols}_{i}_{j}", label_visibility="collapsed"))
        values.append(row)
    return to_matrix(values)


PRESETS = {
    (2, "Invertible example"): [[1, 1], [1, -2]],
    (2, "Singular example"): [[2, 4], [1, 2]],
    (3, "Invertible example"): [[1, 1, 1], [1, -1, 0], [2, -1, -1]],
    (3, "Singular example"): [[1, 2, 3], [2, 4, 6], [1, 0, 1]],
}


def matrix_chooser(prefix, label="Matrix A"):
    """Size selector + preset selector + editable grid. Returns (A, n)."""
    c1, c2 = st.columns(2)
    n = c1.radio("Matrix size", [2, 3], horizontal=True, format_func=lambda s: f"{s} × {s}", key=f"{prefix}_size")
    kind = c2.radio("Start from", ["Invertible example", "Singular example"], horizontal=True, key=f"{prefix}_kind")
    A = matrix_input(label, n, n, PRESETS[(n, kind)], key=f"{prefix}_{kind[:3]}")
    return A, n


def numpy_badge(manual, numpy_result, label="NumPy verification"):
    """Compare a manual matrix (Fractions) with a NumPy array and show the outcome."""
    ok = bool(np.allclose(np.array(to_float_list(manual)), np.array(numpy_result, dtype=float), atol=1e-9))
    status_badge(ok, f"{label}: PASSED — the manual answer matches NumPy.",
                 f"{label}: FAILED — the manual answer differs from NumPy.")
    return ok


def np_array(M):
    """Matrix of Fractions -> NumPy float array."""
    return np.array(to_float_list(M), dtype=float)

"""Advanced dataset-based descriptive statistics, regression and correlation."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules import advanced_analysis as aa
from modules import financial_analysis as fa
from modules.ui_helpers import GREEN, MID_BLUE, RED, format_number


def _format_stat(value, decimals=2):
    if isinstance(value, str):
        return value
    return format_number(float(value), decimals)


def _stat_rows(stats):
    rows = []
    for label, key in [
        ("Count", "count"),
        ("Mean", "mean"),
        ("Median", "median"),
        ("Variance", "variance"),
        ("Standard deviation", "standard_deviation"),
        ("Minimum", "minimum"),
        ("Maximum", "maximum"),
        ("Range", "range"),
    ]:
        rows.append({
            "Statistic": label,
            "Income": _format_stat(stats["Income"][key]),
            "Expenses": _format_stat(stats["Expenses"][key]),
            "Savings": _format_stat(stats["Savings"][key]),
        })

    mode_text = lambda result: (
        ", ".join(format_number(value) for value in result["mode_values"])
        if result["mode_values"] else "No repeated monthly value"
    )
    rows.append({
        "Statistic": "Mode",
        "Income": mode_text(stats["Income"]),
        "Expenses": mode_text(stats["Expenses"]),
        "Savings": mode_text(stats["Savings"]),
    })
    return pd.DataFrame(rows)


def _descriptive_tab(monthly, stats, category_mode, categories):
    st.subheader("Descriptive Statistical Analysis")
    st.markdown(
        f"These statistics are calculated from the {len(monthly)} dataset-derived monthly totals. "
        "Variance and standard deviation use the population formulas because all dataset periods "
        "are included."
    )
    st.dataframe(_stat_rows(stats), hide_index=True, use_container_width=True)

    st.markdown("**Most frequent source expense category**")
    st.write(
        f"{', '.join(category_mode['mode_categories'])} — "
        f"{category_mode['mode_count']:,} source records"
    )
    st.dataframe(
        category_mode["counts"].rename("Record count").to_frame(),
        use_container_width=True,
    )

    st.markdown("#### Formulas")
    st.latex(r"\bar{x} = \frac{\sum_{i=1}^{n}x_i}{n}")
    st.latex(
        r"\text{Median} = "
        r"\begin{cases}"
        r"x_{(n+1)/2}, & n\text{ odd}\\"
        r"\frac{x_{(n/2)}+x_{(n/2+1)}}{2}, & n\text{ even}"
        r"\end{cases}"
    )
    st.latex(r"\text{Mode} = \text{value with the highest frequency}")
    st.latex(r"\sigma^2 = \frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n}")
    st.latex(r"\sigma = \sqrt{\sigma^2}")
    st.latex(r"\text{Range} = x_{\max}-x_{\min}")
    st.markdown(
        "`x_i` is each monthly value, `n` is the number of periods, `x̄` is the mean, "
        "`x_(k)` is the kth value after sorting, `σ²` is population variance and `σ` "
        "is population standard deviation."
    )

    with st.expander("Show numerical working from the dataset"):
        for name in ("Income", "Expenses", "Savings"):
            result = stats[name]
            st.markdown(f"**{name}**")
            st.markdown(
                f"n = {result['count']};  Σx = {format_number(result['sum'])};  "
                f"x̄ = {format_number(result['mean'])};  median = "
                f"{format_number(result['median'])}"
            )
            st.markdown(
                f"σ² = {format_number(result['variance'])};  "
                f"σ = {format_number(result['standard_deviation'])};  "
                f"minimum = {format_number(result['minimum'])} "
                f"({result['minimum_label']});  maximum = "
                f"{format_number(result['maximum'])} ({result['maximum_label']});  "
                f"range = {format_number(result['range'])}"
            )

    expenses = aa.monthly_expenses(monthly, expense_categories=categories)
    chart_data = pd.DataFrame({
        "Period": monthly.index,
        "Income": monthly["Income"],
        "Expenses": expenses,
        "Savings": monthly["Savings"],
    })
    fig = px.line(
        chart_data,
        x="Period",
        y=["Income", "Expenses", "Savings"],
        title="Monthly financial series",
        labels={"value": "Dataset amount", "variable": "Series"},
    )
    st.plotly_chart(fig)

    expense_stats = stats["Expenses"]
    st.info(
        f"Monthly expenses have a mean of {format_number(expense_stats['mean'])}, "
        f"standard deviation of {format_number(expense_stats['standard_deviation'])}, "
        f"and range of {format_number(expense_stats['range'])}. "
        f"The lowest month is {expense_stats['minimum_label']} and the highest is "
        f"{expense_stats['maximum_label']}."
    )


def _regression_tab(monthly, regression, categories):
    st.subheader("Linear Regression and Expense Prediction")
    if regression is None:
        st.info("At least two monthly periods are required to compute linear regression.")
        return
    st.markdown(
        "The model uses month number `x = 1, 2, ..., n` and monthly expense `y`. "
        "It predicts future expenses by extending the fitted straight line."
    )
    st.latex(r"y = mx + c")
    st.latex(r"m = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2}")
    st.latex(r"c = \bar{y} - m\bar{x}")
    st.markdown(
        "`x_i` is the month number, `y_i` is the monthly expense, `m` is slope, "
        "`c` is the intercept, `x̄` is the mean month number and `ȳ` is the mean expense."
    )

    future_count = st.slider(
        "Number of future periods to predict",
        min_value=1,
        max_value=12,
        value=6,
        key="advanced_future_months",
    )
    n = regression["count"]
    future_x = np.arange(n + 1, n + future_count + 1, dtype=float)
    future_labels = aa.future_period_labels(monthly.index, future_count)
    future_values = regression["predict"](future_x)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly.index,
        y=aa.monthly_expenses(monthly, expense_categories=categories),
        mode="lines+markers",
        name="Actual expenses",
        line={"color": MID_BLUE},
    ))
    fig.add_trace(go.Scatter(
        x=monthly.index,
        y=regression["fitted"],
        mode="lines",
        name="Regression line",
        line={"color": GREEN},
    ))
    fig.add_trace(go.Scatter(
        x=future_labels,
        y=future_values,
        mode="lines+markers",
        name="Future predictions",
        line={"color": RED, "dash": "dash"},
    ))
    fig.update_layout(
        title="Actual, fitted and predicted monthly expenses",
        xaxis_title="Period",
        yaxis_title="Dataset amount",
    )
    st.plotly_chart(fig)

    prediction_table = pd.DataFrame({
        "Future period": future_labels,
        "Predicted expense": [format_number(value) for value in future_values],
    })
    st.dataframe(prediction_table, hide_index=True, use_container_width=True)

    with st.expander("Show numerical regression working"):
        st.markdown(
            f"n = {n};  x̄ = {format_number(regression['x_mean'])};  "
            f"ȳ = {format_number(regression['y_mean'])}"
        )
        st.markdown(
            f"Σ(x-x̄)(y-ȳ) = {format_number(regression['numerator'])};  "
            f"Σ(x-x̄)² = {format_number(regression['x_sum_squares'])}"
        )
        st.markdown(
            f"m = {format_number(regression['numerator'])} / "
            f"{format_number(regression['x_sum_squares'])} = "
            f"{format_number(regression['slope'])}"
        )
        st.markdown(
            f"c = {format_number(regression['y_mean'])} - "
            f"({format_number(regression['slope'])} × "
            f"{format_number(regression['x_mean'])}) = "
            f"{format_number(regression['intercept'])}"
        )
        next_x = n + 1
        next_prediction = regression["predict"]([next_x])[0]
        st.markdown(
            f"For the next month x = {next_x}, "
            f"y = ({format_number(regression['slope'])} × {next_x}) + "
            f"{format_number(regression['intercept'])} = "
            f"{format_number(next_prediction)}"
        )
        st.dataframe(
            regression["calculation_rows"].head(5),
            use_container_width=True,
        )
        with st.expander("Full regression calculation table"):
            st.dataframe(regression["calculation_rows"], use_container_width=True)

    slope = regression["slope"]
    direction = "increasing" if slope > 0 else "decreasing" if slope < 0 else "flat"
    st.info(
        f"The fitted slope is {format_number(slope)}, so the model shows a "
        f"{direction} expense trend over the available periods."
    )


def _correlation_tab(correlation_results):
    st.subheader("Pearson Correlation Analysis")
    if correlation_results is None:
        st.info("At least two monthly periods with varying values are required to compute correlation.")
        return
    st.markdown(
        "Pearson's coefficient measures the strength and direction of a linear relationship "
        "between two numerical series."
    )
    st.latex(
        r"r = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}"
        r"{\sqrt{\sum(x_i-\bar{x})^2\sum(y_i-\bar{y})^2}}"
    )
    st.markdown(
        "`r = 1` means perfect positive linear correlation, `r = -1` means perfect negative "
        "linear correlation, and `r = 0` means no linear correlation."
    )

    table = pd.DataFrame([
        {
            "Relationship": name,
            "Correlation r": f"{result['r']:.4f}",
            "Interpretation": result["interpretation"],
        }
        for name, result in correlation_results.items()
    ])
    st.dataframe(table, hide_index=True, use_container_width=True)

    pair_items = list(correlation_results.items())
    first_row = st.columns(2)
    second_row = st.columns(2)
    columns = [first_row[0], first_row[1], second_row[0], second_row[1]]
    for column, (name, result) in zip(columns, pair_items):
        with column:
            chart = px.scatter(
                result["calculation_rows"],
                x=result["x_name"],
                y=result["y_name"],
                title=name,
            )
            chart.update_traces(marker={"size": 7, "opacity": 0.65})
            st.plotly_chart(chart)

    selected = st.selectbox(
        "Show step-by-step calculation for",
        list(correlation_results),
        key="advanced_correlation_pair",
    )
    result = correlation_results[selected]
    st.markdown(f"**Selected relationship:** {selected}")
    st.markdown(
        f"n = {result['count']};  x̄ = {format_number(result['x_mean'])};  "
        f"ȳ = {format_number(result['y_mean'])}"
    )
    st.markdown(
        f"Σ(x-x̄)(y-ȳ) = {format_number(result['numerator'])};  "
        f"Σ(x-x̄)² = {format_number(result['x_sum_squares'])};  "
        f"Σ(y-ȳ)² = {format_number(result['y_sum_squares'])}"
    )
    st.markdown(
        f"Denominator = √({format_number(result['x_sum_squares'])} × "
        f"{format_number(result['y_sum_squares'])}) = "
        f"{format_number(result['denominator'])}"
    )
    st.markdown(
        f"r = {format_number(result['numerator'])} / "
        f"{format_number(result['denominator'])} = {result['r']:.4f}"
    )
    st.dataframe(
        result["calculation_rows"].head(5),
        use_container_width=True,
    )
    with st.expander("Full correlation calculation table"):
        st.dataframe(result["calculation_rows"], use_container_width=True)
    st.info(
        f"{selected}: {result['interpretation']} (r = {result['r']:.4f})."
    )


def render():
    st.title("Advanced Mathematical Analysis")
    st.caption(
        "Dataset-derived descriptive statistics, linear regression and Pearson correlation."
    )
    monthly = st.session_state.data
    source = st.session_state.get("source_data", fa.SOURCE_DATA)
    categories = st.session_state.get("expense_categories", fa.EXPENSE_CATEGORIES)

    try:
        stats = aa.descriptive_statistics_for_monthly_data(monthly, expense_categories=categories)
        category_mode = aa.category_frequency(source)
    except ValueError as error:
        st.error(str(error))
        return

    try:
        regression = aa.linear_regression(
            np.arange(1, len(monthly) + 1, dtype=float),
            aa.monthly_expenses(monthly, expense_categories=categories),
        )
    except ValueError:
        regression = None

    try:
        correlations = aa.correlation_pairs(monthly, expense_categories=categories)
    except ValueError:
        correlations = None

    descriptive_tab, regression_tab, correlation_tab = st.tabs([
        "Descriptive Statistical Analysis",
        "Linear Regression and Expense Prediction",
        "Correlation Analysis",
    ])
    with descriptive_tab:
        _descriptive_tab(monthly, stats, category_mode, categories)
    with regression_tab:
        _regression_tab(monthly, regression, categories)
    with correlation_tab:
        _correlation_tab(correlations)

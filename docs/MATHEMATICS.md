# Main matrix operations

The application uses the source dataset to form a matrix with:

- one row per calendar period;
- one column per source expense category.

## Monthly totals

If `E` is the expense matrix and `1` is a column of ones:

```text
T = E × 1
```

The result contains one total expense value for each period.

## Category totals

If `1ᵀ` is a row of ones:

```text
C = 1ᵀ × E
```

The result contains one total for each expense category.

## Period-to-period change

```text
D = E[2..m] − E[1..m−1]
```

Each row in `D` shows how category expenses changed between consecutive periods.

## Expense allocation

For a selected period:

```text
R = P × A
```

- `P` is a column containing each category's share of total expenses.
- `A` is the observed total expense for the period.
- `R` reconstructs the category amounts from those shares.

The application uses NumPy for the matrix calculations and displays the source-derived values
without assuming a currency.

## Descriptive statistics

For a series `x_1, ..., x_n`:

- Mean: `x̄ = Σx_i / n`
- Median: middle sorted value, or the average of the two middle values.
- Mode: value with the highest frequency.
- Population variance: `σ² = Σ(x_i - x̄)² / n`
- Population standard deviation: `σ = √σ²`
- Range: `x_max - x_min`

The app applies these formulas to monthly income, monthly expenses and actual savings.
For category mode, it counts source `category` records and reports the most frequent category.

## Simple linear regression

The model is:

```text
y = mx + c
```

- `x` is the month number.
- `y` is the monthly expense.
- `m = Σ(x_i - x̄)(y_i - ȳ) / Σ(x_i - x̄)²`
- `c = ȳ - m x̄`

The app uses the historical monthly expense series, shows the fitted line and predicts
future periods by extending the fitted equation.

## Pearson correlation

```text
r = Σ(x_i - x̄)(y_i - ȳ) /
    √[Σ(x_i - x̄)² × Σ(y_i - ȳ)²]
```

The app calculates this coefficient for:

- monthly income and monthly expenses;
- monthly income and savings;
- monthly expenses and savings;
- monthly income and investments.

The result is classified as weak, moderate or strong and positive or negative.

# Smart Personal Finance Matrix Analyzer

A Streamlit application that analyzes the supplied personal-finance dataset using Pandas,
NumPy, and matrix multiplication.

## Dataset

- File: `data/personal_finance_tracker_dataset.txt`
- Records: 3,000
- Columns: 25
- Date range: 2019-01-01 to 2023-11-06
- Calendar periods: 58
- Source categories: 10
- Missing cells: 0

The file is CSV-formatted even though it has a `.txt` extension.

## Main pages

1. **Dashboard** - monthly income, expenses, savings, investment, balance, and charts.
2. **Dataset Records** - original source rows for one period, category totals, and CSV download.
3. **Monthly & Yearly Matrix Analysis** - expense matrix, monthly totals, category totals,
   trends, and period-to-period changes.
4. **Dataset Expense Allocation** - reconstruct source category expenses using `P × A`.
5. **Dataset Explorer** - dataset dimensions, schema, source preview, and category summary.
6. **About** - source, transformations, and the main operations.
7. **Advanced Mathematical Analysis** - descriptive statistics, linear regression and Pearson correlation.

## Data operations

For each calendar month:

- `monthly_income` values are summed to obtain monthly income.
- `actual_savings` values are summed to obtain actual savings.
- `investment_amount` values are summed to obtain investment.
- `monthly_expense_total` values are grouped by `category`.
- Remaining balance is calculated as income minus total expenses.
- Descriptive statistics summarize monthly income, expenses and savings.
- Linear regression predicts future monthly expenses.
- Pearson correlation measures relationships among income, expenses, savings and investments.

The app uses the source dataset for all financial reports. The source file does not identify a
currency, so amounts are shown as dataset values without assuming rupees or dollars.

## Matrix operations

- Monthly totals: `E × 1`
- Category totals: `1ᵀ × E`
- Period-to-period change: `E[2..m] − E[1..m−1]`
- Expense allocation: `P × A`

## Advanced mathematics

- Mean, median, mode, population variance, population standard deviation, minimum,
  maximum and range.
- Simple linear regression: `y = mx + c`.
- Pearson correlation:
  `r = Σ[(x - x̄)(y - ȳ)] / √[Σ(x - x̄)² × Σ(y - ȳ)²]`.

The calculations are implemented in `modules/advanced_analysis.py`. The Streamlit page
`views/page_advanced_analysis.py` shows formulas, actual dataset calculations, tables,
charts and practical interpretation.

## Run

```powershell
cd smart_finance_analyzer
python -m streamlit run app.py
```

Open `http://127.0.0.1:8501`.

## Test

```powershell
python -m pytest -v
```

# AI-Based Company Financial Forecasting System

## Project Overview
This project analyzes historical company financial data and predicts future revenue, expenses, and profit using machine learning.

## Features
- Reads a CSV file path from the user
- Automatically detects common financial columns
- Processes company financial data month-wise
- Forecasts the next 12 months of revenue, expenses, and profit
- Generates charts for financial forecasting and expense breakdown
- Saves cleaned processed data and future prediction data

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Required CSV Columns
Best with:
- Date
- Revenue
- Total_Expenses
- Net_Profit

Optional:
- COGS
- Marketing_Expense
- Salary_Expense
- Rent_Utilities
- Other_Expense
- Tax
- Cash_Reserve

## How to Run
1. Install libraries:
   pip install pandas numpy matplotlib scikit-learn

2. Run:
   python financial_forecasting.py

3. Enter the full CSV path when asked.

## Output Files
- cleaned_financial_data.csv
- future_financial_predictions.csv
- financial_forecast_chart.png
- expense_breakdown_chart.png (if available)

## Quick demo
The included `sample_financial_data.csv` contains 24 months of synthetic, illustrative data, not real company records. Enter its path when prompted. Outputs are saved beside the input CSV.

## Limitations
This educational prototype uses linear regression and a random train/test split. It assumes consecutive monthly observations and does not model seasonality or uncertainty. Use chronological validation for meaningful forecasting evaluation. At least six valid monthly records are required. Results are not financial advice.

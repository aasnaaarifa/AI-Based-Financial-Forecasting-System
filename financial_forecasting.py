import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

print("=" * 70)
print("      AI-Based Company Financial Forecasting System")
print("=" * 70)

csv_path = input("Enter full path of CSV file: ").strip().replace('"', '')

df = pd.read_csv(csv_path)

print("\n[OK] Dataset loaded successfully")
print("Rows:", df.shape[0], "Columns:", df.shape[1])

df.columns = [col.strip() for col in df.columns]

def find_column(candidates):
    for candidate in candidates:
        for col in df.columns:
            if col.lower() == candidate.lower():
                return col
    for candidate in candidates:
        for col in df.columns:
            if candidate.lower() in col.lower():
                return col
    return None

date_col = find_column(["date", "record_date", "month", "period", "quarter"])
revenue_col = find_column(["revenue", "sales", "income", "total revenue", "net sales"])
expense_col = find_column(["total_expenses", "total expenses", "expenses", "expense", "operating expenses"])
profit_col = find_column(["net_profit", "net profit", "profit", "net income", "earnings"])

cogs_col = find_column(["cogs", "cost of goods sold"])
marketing_col = find_column(["marketing_expense", "marketing expense", "marketing"])
salary_col = find_column(["salary_expense", "salary expense", "salary", "wages"])
rent_col = find_column(["rent_utilities", "rent utilities", "rent"])
other_col = find_column(["other_expense", "other expense"])
tax_col = find_column(["tax", "tax_expense", "tax expense"])
cash_col = find_column(["cash_reserve", "cash reserve", "cash"])

if date_col is None:
    raise ValueError("No Date column found in the CSV file.")

if revenue_col is None:
    raise ValueError("No Revenue column found in the CSV file.")

if expense_col is None:
    raise ValueError("No Total Expenses column found in the CSV file.")

df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df[revenue_col] = pd.to_numeric(df[revenue_col], errors="coerce")
df[expense_col] = pd.to_numeric(df[expense_col], errors="coerce")

if profit_col is not None:
    df[profit_col] = pd.to_numeric(df[profit_col], errors="coerce")

optional_cols = [cogs_col, marketing_col, salary_col, rent_col, other_col, tax_col, cash_col]
for col in optional_cols:
    if col is not None:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=[date_col, revenue_col, expense_col])

df["Period"] = df[date_col].dt.to_period("M").astype(str)

group_dict = {
    revenue_col: "sum",
    expense_col: "sum"
}

if profit_col is not None:
    group_dict[profit_col] = "sum"

for col in optional_cols:
    if col is not None:
        group_dict[col] = "sum"

monthly_df = df.groupby("Period").agg(group_dict).reset_index()

monthly_df.rename(columns={
    revenue_col: "Revenue",
    expense_col: "Expenses"
}, inplace=True)

if profit_col is not None:
    monthly_df.rename(columns={profit_col: "Profit"}, inplace=True)
else:
    monthly_df["Profit"] = monthly_df["Revenue"] - monthly_df["Expenses"]

rename_map = {}
if cogs_col is not None:
    rename_map[cogs_col] = "COGS"
if marketing_col is not None:
    rename_map[marketing_col] = "Marketing_Expense"
if salary_col is not None:
    rename_map[salary_col] = "Salary_Expense"
if rent_col is not None:
    rename_map[rent_col] = "Rent_Utilities"
if other_col is not None:
    rename_map[other_col] = "Other_Expense"
if tax_col is not None:
    rename_map[tax_col] = "Tax"
if cash_col is not None:
    rename_map[cash_col] = "Cash_Reserve"

monthly_df.rename(columns=rename_map, inplace=True)

monthly_df = monthly_df.sort_values("Period").reset_index(drop=True)
monthly_df["Month_Number"] = np.arange(1, len(monthly_df) + 1)

print("\n[OK] Monthly processed company data:")
print(monthly_df.head(10).to_string(index=False))

print("\n[#] Dataset Summary")
print(f"Monthly records: {len(monthly_df)}")
print(f"Revenue range : {monthly_df['Revenue'].min():,.2f} - {monthly_df['Revenue'].max():,.2f}")
print(f"Expense range : {monthly_df['Expenses'].min():,.2f} - {monthly_df['Expenses'].max():,.2f}")
print(f"Profit range  : {monthly_df['Profit'].min():,.2f} - {monthly_df['Profit'].max():,.2f}")

X = monthly_df[["Month_Number"]].values
targets = ["Revenue", "Expenses", "Profit"]

if len(monthly_df) < 6:
    raise ValueError("At least 6 monthly records are required for forecasting.")

models = {}
metrics = {}

print("\n[*] Training Linear Regression models...")

for target in targets:
    y = monthly_df[target].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    models[target] = model
    metrics[target] = {"MAE": mae, "R2": r2}

    print(f"{target:10s} -> R² = {r2:.4f}, MAE = {mae:,.2f}")

print("\n[>] Predicting next 12 months...")

last_month_num = int(monthly_df["Month_Number"].max())
last_period = pd.Period(monthly_df["Period"].iloc[-1], freq="M")

future_months = np.arange(last_month_num + 1, last_month_num + 13).reshape(-1, 1)
future_labels = [(last_period + i).strftime("%b-%Y") for i in range(1, 13)]

predictions = {}
for target in targets:
    predictions[target] = models[target].predict(future_months)

pred_df = pd.DataFrame({
    "Month": future_labels,
    "Predicted_Revenue": predictions["Revenue"],
    "Predicted_Expenses": predictions["Expenses"],
    "Predicted_Profit": predictions["Profit"]
})

print("\nPredicted Next 12 Months:")
print(pred_df.to_string(index=False))

expense_parts = []
for col in ["COGS", "Marketing_Expense", "Salary_Expense", "Rent_Utilities", "Other_Expense", "Tax"]:
    if col in monthly_df.columns:
        expense_parts.append(col)

expense_summary = None
if len(expense_parts) > 0:
    expense_summary = monthly_df[expense_parts].sum().sort_values(ascending=False)

print("\n[~] Generating charts...")

plt.figure(figsize=(14, 7))
plt.plot(monthly_df["Month_Number"], monthly_df["Revenue"], label="Historical Revenue", linewidth=2)
plt.plot(monthly_df["Month_Number"], monthly_df["Expenses"], label="Historical Expenses", linewidth=2)
plt.plot(monthly_df["Month_Number"], monthly_df["Profit"], label="Historical Profit", linewidth=2)
plt.plot(future_months.flatten(), predictions["Revenue"], "--", label="Predicted Revenue", linewidth=2)
plt.plot(future_months.flatten(), predictions["Expenses"], "--", label="Predicted Expenses", linewidth=2)
plt.plot(future_months.flatten(), predictions["Profit"], "--", label="Predicted Profit", linewidth=2)
plt.axvline(x=last_month_num, linestyle=":")
plt.title("Company Financial Forecasting")
plt.xlabel("Month Number")
plt.ylabel("Amount")
plt.legend()
plt.tight_layout()

save_folder = os.path.dirname(csv_path)
chart1_path = os.path.join(save_folder, "financial_forecast_chart.png")
plt.savefig(chart1_path, dpi=150)
plt.close()

if expense_summary is not None:
    plt.figure(figsize=(10, 6))
    expense_summary.plot(kind="bar")
    plt.title("Total Expense Breakdown")
    plt.xlabel("Expense Category")
    plt.ylabel("Total Amount")
    plt.xticks(rotation=30)
    plt.tight_layout()
    chart2_path = os.path.join(save_folder, "expense_breakdown_chart.png")
    plt.savefig(chart2_path, dpi=150)
    plt.close()
else:
    chart2_path = None

cleaned_csv_path = os.path.join(save_folder, "cleaned_financial_data.csv")
forecast_csv_path = os.path.join(save_folder, "future_financial_predictions.csv")

monthly_df.to_csv(cleaned_csv_path, index=False)
pred_df.to_csv(forecast_csv_path, index=False)

print("\n" + "=" * 70)
print("                           SUMMARY REPORT")
print("=" * 70)

for t, m in metrics.items():
    print(f"{t:10s} -> R² Score: {m['R2']:.4f}, MAE: {m['MAE']:,.2f}")

avg_rev = np.mean(predictions["Revenue"])
avg_exp = np.mean(predictions["Expenses"])
avg_profit = np.mean(predictions["Profit"])

print(f"\nAverage predicted revenue for next year : {avg_rev:,.2f}")
print(f"Average predicted expenses for next year: {avg_exp:,.2f}")
print(f"Average predicted profit for next year  : {avg_profit:,.2f}")

if avg_profit > 0:
    print("\n[OK] Company is forecasted to remain profitable.")
else:
    print("\n[!] Company may face losses in future periods.")

if expense_summary is not None:
    print("\nTop Expense Categories:")
    for category, value in expense_summary.items():
        print(f"{category:20s}: {value:,.2f}")

print("\nFiles generated:")
print("1.", cleaned_csv_path)
print("2.", forecast_csv_path)
print("3.", chart1_path)
if chart2_path is not None:
    print("4.", chart2_path)
print("=" * 70)
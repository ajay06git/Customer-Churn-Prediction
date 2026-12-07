
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load 1000 rows dataset
df = pd.read_csv("data/customer_churn_1000.csv")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# 1. First 5 rows
print("\nFIRST 5 ROWS")
print(df.head())

# 2. Dataset shape
print("\nDATASET SHAPE")
print(df.shape)

# 3. Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# 4. Dataset information
print("\nDATASET INFORMATION")
df.info()

# 5. Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 6. Duplicate rows
print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

# 7. Churn count
print("\nCHURN COUNT")
print(df["Churn"].value_counts())

# 8. Churn percentage
print("\nCHURN PERCENTAGE")
print(df["Churn"].value_counts(normalize=True) * 100)


# 9. Statistical Summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# 10. Categorical Column Summary
print("\nCATEGORICAL SUMMARY")
print(df.describe(include="str"))


# 11. Churn Count Visualization

churn_counts = df["Churn"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(churn_counts.index, churn_counts.values)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")

plt.savefig("visualizations/churn_distribution.png")
plt.show()


# 12. Gender vs Churn

gender_churn = pd.crosstab(
    df["gender"],
    df["Churn"]
)

gender_churn.plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Gender vs Customer Churn")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.legend(title="Churn")

plt.tight_layout()
plt.savefig("visualizations/gender_vs_churn.png")
plt.show()


# 13. Contract vs Churn

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"]
)

contract_churn.plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.legend(title="Churn")

plt.tight_layout()
plt.savefig("visualizations/contract_vs_churn.png")
plt.show()


# 14. Tenure vs Churn

plt.figure(figsize=(8, 5))

for status in df["Churn"].unique():
    plt.hist(
        df[df["Churn"] == status]["tenure"],
        bins=20,
        alpha=0.6,
        label=status
    )

plt.title("Tenure vs Customer Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")
plt.legend(title="Churn")

plt.tight_layout()
plt.savefig("visualizations/tenure_vs_churn.png")
plt.show()


# 15. Monthly Charges vs Churn

plt.figure(figsize=(8, 5))

for status in df["Churn"].unique():
    plt.hist(
        df[df["Churn"] == status]["MonthlyCharges"],
        bins=20,
        alpha=0.6,
        label=status
    )

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Monthly Charges")
plt.ylabel("Number of Customers")
plt.legend(title="Churn")

plt.tight_layout()
plt.savefig("visualizations/monthly_charges_vs_churn.png")
plt.show()


# 16. Total Charges vs Churn

plt.figure(figsize=(8, 5))

for status in df["Churn"].unique():
    plt.hist(
        df[df["Churn"] == status]["TotalCharges"].dropna(),
        bins=20,
        alpha=0.6,
        label=status
    )

plt.title("Total Charges vs Customer Churn")
plt.xlabel("Total Charges")
plt.ylabel("Number of Customers")
plt.legend(title="Churn")

plt.tight_layout()
plt.savefig("visualizations/total_charges_vs_churn.png")
plt.show()


# 17. Churn Percentage by Contract

contract_percentage = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("\nCHURN PERCENTAGE BY CONTRACT")
print(contract_percentage)

contract_percentage.plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Churn Percentage by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Percentage (%)")
plt.xticks(rotation=0)
plt.legend(title="Churn")

plt.tight_layout()
plt.savefig("visualizations/contract_churn_percentage.png")
plt.show()


# 18. Correlation Heatmap

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(8, 6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Customer Churn Dataset Correlation Heatmap")

plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png")
plt.show()


# 19. EDA Final Summary

total_customers = len(df)

churned_customers = (df["Churn"] == "Yes").sum()
retained_customers = (df["Churn"] == "No").sum()

churn_rate = (churned_customers / total_customers) * 100

print("\n========== EDA FINAL SUMMARY ==========")

print("Total Customers:", total_customers)
print("Churned Customers:", churned_customers)
print("Retained Customers:", retained_customers)
print("Churn Rate:", round(churn_rate, 2), "%")

print("\nAverage Tenure:", round(df["tenure"].mean(), 2))
print("Average Monthly Charges:", round(df["MonthlyCharges"].mean(), 2))
print("Average Total Charges:", round(df["TotalCharges"].mean(), 2))

print("\n=======================================")

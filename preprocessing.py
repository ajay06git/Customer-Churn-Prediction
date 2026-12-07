
import pandas as pd

# Load dataset
df = pd.read_csv("data/customer_churn_1000.csv")

print("Original Dataset Shape:", df.shape)

# Remove unnecessary customer ID
df = df.drop("customerID", axis=1)

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Fill missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Check missing values again
print("\nMissing Values After Cleaning:")
print(df.isnull().sum().sum())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check dataset information
print("\nDataset Information:")
print(df.info())

print("\nUpdated Dataset Shape:", df.shape)

# Find missing TotalCharges row
print("\nROW WITH MISSING TOTAL CHARGES:")
print(df[df["TotalCharges"].isnull()])

print("\nMISSING ROW DETAILS:")

print(
    df.loc[
        df["TotalCharges"].isnull(),
        ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
)


# Categorical columns before encoding

print("\nCATEGORICAL COLUMNS:")

categorical_columns = df.select_dtypes(
    include="str"
).columns.tolist()

print(categorical_columns)

print("\nUNIQUE VALUES:")

for column in categorical_columns:
    print(column, ":", df[column].unique())


# Binary Encoding

binary_columns = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "Churn"
]

for column in binary_columns:
    if column == "gender":
        df[column] = df[column].map({
            "Female": 0,
            "Male": 1
        })
    else:
        df[column] = df[column].map({
            "No": 0,
            "Yes": 1
        })


# One-Hot Encoding

multi_columns = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod"
]

df = pd.get_dummies(
    df,
    columns=multi_columns,
    dtype=int
)


# Check encoded dataset

print("\nENCODED DATASET:")
print(df.head())

print("\nNEW DATASET SHAPE:")
print(df.shape)

print("\nDATA TYPES:")
print(df.dtypes)

# Save Preprocessed Dataset

df.to_csv(
    "data/customer_churn_cleaned.csv",
    index=False
)

print("\nPreprocessed Dataset Saved Successfully!")
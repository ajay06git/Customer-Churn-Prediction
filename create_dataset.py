
import pandas as pd

# Load original dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Select 1000 random rows
small_df = df.sample(n=1000, random_state=42)

# Save new dataset
small_df.to_csv(
    "data/customer_churn_1000.csv",
    index=False
)

print("1000 Rows Dataset Created Successfully!")
print("Dataset Shape:", small_df.shape)
print(small_df.head())

"""Creates a messy sample CSV (data/sample_customers.csv) to test the project."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
n = 200
df = pd.DataFrame({
    "customer_id": range(1, n + 1),
    "name": [f"  Customer {i} " for i in range(1, n + 1)],
    "age": rng.integers(18, 70, n).astype(float),
    "annual_income": rng.normal(50000, 15000, n).round(2),
    "spending_score": rng.integers(1, 100, n).astype(float),
    "city": rng.choice(["Hyderabad", "Mumbai", "Delhi", "Chennai"], n),
})
# make it messy
for col in ["age", "annual_income", "spending_score"]:
    df.loc[rng.choice(n, 12, replace=False), col] = np.nan
df.loc[rng.choice(n, 8, replace=False), "city"] = np.nan
df.loc[[5, 50, 120], "annual_income"] = [500000, 650000, 700000]   # outliers
df = pd.concat([df, df.sample(10, random_state=1)], ignore_index=True)  # duplicates
df.to_csv("data/sample_customers.csv", index=False)
print("Created data/sample_customers.csv with", len(df), "rows")

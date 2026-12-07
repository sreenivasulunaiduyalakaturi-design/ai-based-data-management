"""Command line usage:  python cli.py data/sample_customers.csv [-k 3]"""
import argparse
import os
import pandas as pd
from data_manager import run_pipeline

p = argparse.ArgumentParser(description="AI-Based Data Management (CLI)")
p.add_argument("csv", help="path to input CSV file")
p.add_argument("-k", type=int, default=3, help="number of clusters (default 3)")
p.add_argument("-o", "--output", default="outputs/cleaned_data.csv")
a = p.parse_args()

df = pd.read_csv(a.csv)
r = run_pipeline(df, k=a.k)

print("\n=== BEFORE ===");  [print(f"  {k}: {v}") for k, v in r["before"].items()]
print("\n=== CLEANING LOG ==="); [print("  -", l) for l in r["log"]]
print("\n=== AFTER ===");   [print(f"  {k}: {v}") for k, v in r["after"].items()]
print(f"\nOutliers detected : {r['outliers']}")
print(f"Cluster sizes     : {r['cluster_sizes']}")

os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
r["data"].to_csv(a.output, index=False)
print(f"\nCleaned file saved to {a.output}")

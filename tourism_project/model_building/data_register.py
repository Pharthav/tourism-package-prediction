"""Check the tourism dataset has the expected columns and print a summary.

Run from the repo root: python tourism_project/model_building/data_register.py
"""
import sys
from pathlib import Path

import pandas as pd

# path relative to this file so it works from any folder
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tourism.csv"

# 20 columns from the data dictionary
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "Occupation",
    "Gender", "NumberOfPersonVisiting", "PreferredPropertyStar", "MaritalStatus",
    "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting", "Designation",
    "MonthlyIncome", "PitchSatisfactionScore", "ProductPitched", "NumberOfFollowups",
    "DurationOfPitch",
]
TARGET = "ProdTaken"

df = pd.read_csv(DATA_PATH)
print(f"Dataset: {DATA_PATH}")

# stop with an error if a column is missing (this makes the workflow fail here)
missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
if missing:
    sys.exit(f"ERROR: expected columns missing from the dataset: {missing}")
print("All 20 expected columns are present.")

# extra columns are only reported, prep.py drops them
extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
print(f"Extra columns: {extra if extra else 'none'}")

print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\nData types:")
print(df.dtypes.to_string())
print(f"\nMissing values per column (total {int(df.isna().sum().sum())}):")
print(df.isna().sum().to_string())
print(f"\nDuplicate rows: {int(df.duplicated().sum())}")
print(f"Duplicate CustomerIDs: {int(df['CustomerID'].duplicated().sum())}")

# class balance
counts = df[TARGET].value_counts().sort_index()
print(f"\nTarget balance ({TARGET}):")
for label, n in counts.items():
    print(f"  {label}: {n} ({n / len(df):.2%})")

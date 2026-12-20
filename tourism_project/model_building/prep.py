"""Clean the tourism dataset and split it into train and test files.

Run from the repo root: python tourism_project/model_building/prep.py
Saves Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv in the current folder.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tourism.csv"
TARGET = "ProdTaken"

df = pd.read_csv(DATA_PATH)
print(f"Loaded {DATA_PATH.name}: {df.shape[0]} rows x {df.shape[1]} columns")

# Unnamed: 0 = old row index, CustomerID = just an ID,
# Designation = always matches ProductPitched, so it is a duplicate
DROP_COLUMNS = ["Unnamed: 0", "CustomerID", "Designation"]
df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
print(f"Dropped columns: {DROP_COLUMNS}")

# remove extra spaces in text columns
text_cols = df.select_dtypes(include="object").columns
df[text_cols] = df[text_cols].apply(lambda s: s.str.strip())

df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})  # typo
# assuming Unmarried means Single (data dictionary only has Single, Married, Divorced)
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})
for col in ["Gender", "MaritalStatus"]:
    print(f"{col} after cleaning: {df[col].value_counts().to_dict()}")

# no missing values right now, but print them if a new file has any
# (train.py fills them in)
n_missing = int(df.isna().sum().sum())
print(f"Missing values after cleaning: {n_missing}")
if n_missing:
    print(df.isna().sum()[lambda s: s > 0].to_string())

X = df.drop(columns=[TARGET])
y = df[TARGET]

# 80/20 split, stratified so both parts have the same % of buyers
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print(f"\nFeatures used ({X.shape[1]}): {list(X.columns)}")
for name, part_X, part_y in [("Train", Xtrain, ytrain), ("Test", Xtest, ytest)]:
    print(f"{name}: X {part_X.shape}, y {part_y.shape}, buyers (ProdTaken=1) {part_y.mean():.2%}")
print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")

import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
import os

# Load parameters
with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)

split_ratio = params["prepare"]["split_ratio"]
random_state = params["prepare"]["random_state"]

# Data importing
df = pd.read_csv("data/raw/data.csv")

# Train & test split
train, test = train_test_split(df, test_size=split_ratio, random_state=random_state)

# Export data
os.makedirs("data/processed", exist_ok=True)
train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print(f"Train: {len(train)} rows, Test: {len(test)} rows")

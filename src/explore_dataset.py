
import pandas as pd
from pathlib import Path

# Dataset location
DATA_PATH = Path("data/raw/Resume.csv")

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display first five records
print("\nFirst 5 Records:")
print(df.head())

# Dataset information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Display category distribution
if "Category" in df.columns:
    print("\nResume Categories:")
    print(df["Category"].value_counts())

print("\n========== EXPLORATION COMPLETED ==========")

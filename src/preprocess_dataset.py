
import pandas as pd
import sys
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.text_preprocessor import clean_resume_text

# Dataset paths
INPUT_PATH = BASE_DIR / "data" / "raw" / "Resume.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "Resume_Cleaned.csv"

print("Loading dataset...")

# Load original dataset
df = pd.read_csv(INPUT_PATH)

print("Original dataset:", df.shape)

# Keep only required columns
df = df[["ID", "Resume_str", "Category"]].copy()

# Clean resume text using shared preprocessing helper
df["Resume_str"] = df["Resume_str"].apply(
    lambda value: "" if pd.isna(value) else clean_resume_text(value)
)

# Remove empty resumes
df = df[df["Resume_str"] != ""]

# Standardize categories
df["Category"] = df["Category"].str.strip().str.upper()

# Remove duplicate resumes
df = df.drop_duplicates(
    subset=["Resume_str", "Category"]
)

# Reset index
df = df.reset_index(drop=True)

# Save processed dataset
OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

print("\n========== CLEANING REPORT ==========")

print("Final dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nRemaining duplicates:")
print(df.duplicated(subset=["Resume_str", "Category"]).sum())

print("\nCategory distribution:")
print(df["Category"].value_counts())

print("\nCleaned dataset saved successfully!")
print(OUTPUT_PATH)

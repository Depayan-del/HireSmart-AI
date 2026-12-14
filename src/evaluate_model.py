
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "Resume_Cleaned.csv"

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "model_comparison_best_pipeline.pkl"
)

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATASET
# ==========================================

print("\n========== DAY 14: MODEL EVALUATION ==========\n")

df = pd.read_csv(DATA_PATH)

X = df["Resume_str"].fillna("").astype(str)
y = df["Category"]

print("Dataset shape:", df.shape)
print("Total categories:", y.nunique())


# ==========================================
# RECREATE THE SAME TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# LOAD BEST RANDOM FOREST PIPELINE
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("\nRandom Forest pipeline loaded successfully!")


# ==========================================
# PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


print("\n========== PERFORMANCE SUMMARY ==========")

print(f"Accuracy:       {accuracy * 100:.2f}%")
print(f"Macro Precision:{precision * 100:.2f}%")
print(f"Macro Recall:   {recall * 100:.2f}%")
print(f"Macro F1-score: {macro_f1 * 100:.2f}%")
print(f"Weighted F1:    {weighted_f1 * 100:.2f}%")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

report_path = REPORT_DIR / "classification_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write("HIRESMART AI - CLASSIFICATION REPORT\n\n")
    file.write(report)


# Save detailed classification report as CSV
report_dict = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

report_df.to_csv(
    REPORT_DIR / "classification_report.csv"
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

labels = model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    REPORT_DIR / "confusion_matrix.csv"
)

print("\nConfusion matrix saved successfully!")


# ==========================================
# CONFUSION MATRIX VISUALIZATION
# ==========================================

plt.figure(figsize=(20, 18))

plt.imshow(cm, interpolation="nearest")

plt.title("HireSmart AI - Random Forest Confusion Matrix")

plt.colorbar()

plt.xticks(
    range(len(labels)),
    labels,
    rotation=90,
    fontsize=7
)

plt.yticks(
    range(len(labels)),
    labels,
    fontsize=7
)

plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# SAVE PERFORMANCE SUMMARY
# ==========================================

metrics = {
    "Metric": [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-score",
        "Weighted F1-score"
    ],
    "Score (%)": [
        round(accuracy * 100, 2),
        round(precision * 100, 2),
        round(recall * 100, 2),
        round(macro_f1 * 100, 2),
        round(weighted_f1 * 100, 2)
    ]
}

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    REPORT_DIR / "model_performance_summary.csv",
    index=False
)

print("\n========== DAY 14 COMPLETED ==========")

print("\nGenerated files:")
print("1. classification_report.txt")
print("2. classification_report.csv")
print("3. confusion_matrix.csv")
print("4. confusion_matrix.png")
print("5. model_performance_summary.csv")

print("\nAll reports saved inside the reports folder.")

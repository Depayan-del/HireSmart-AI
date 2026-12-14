
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# =========================================
# 1. LOAD DATASET
# =========================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv("data/processed/Resume_Cleaned.csv")

text_column = "Resume_str" if "Resume_str" in df.columns else "Resume_text"

X = df[text_column].fillna("").astype(str)
y = df["Category"]

print("Dataset shape:", df.shape)
print("Number of categories:", y.nunique())

# =========================================
# 2. TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# =========================================
# 3. DEFINE CROSS VALIDATION
# =========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# =========================================
# 4. DEFINE MACHINE LEARNING MODELS
# =========================================

models = {
    "Logistic Regression": LogisticRegression(
        C=10,
        max_iter=3000,
        class_weight="balanced"
    ),

    "Multinomial Naive Bayes": MultinomialNB(
        alpha=0.1
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

# =========================================
# 5. EVALUATE MODELS
# =========================================

results = []
trained_pipelines = {}

for model_name, classifier in models.items():

    print("\n========================================")
    print("Evaluating:", model_name)
    print("========================================")

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                max_features=10000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        ("classifier", classifier)
    ])

    # 5-fold cross-validation
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision_macro": "precision_macro",
            "recall_macro": "recall_macro",
            "f1_macro": "f1_macro",
            "f1_weighted": "f1_weighted"
        },
        n_jobs=1,
        return_train_score=False
    )

    mean_cv_f1 = cv_results["test_f1_macro"].mean()

    print(
        "Mean CV Macro F1:",
        round(mean_cv_f1, 4)
    )

    print(
        "CV Standard Deviation:",
        round(cv_results["test_f1_macro"].std(), 4)
    )

    # Train on the complete training split
    pipeline.fit(X_train, y_train)

    # Evaluate on unseen test data
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test, y_pred,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "CV Macro F1": mean_cv_f1,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    })

    trained_pipelines[model_name] = pipeline

    print("\nTest Accuracy:", round(accuracy * 100, 2), "%")
    print("Test Precision:", round(precision, 4))
    print("Test Recall:", round(recall, 4))
    print("Test Macro F1:", round(macro_f1, 4))
    print("Test Weighted F1:", round(weighted_f1, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

# =========================================
# 6. COMPARE ALL MODELS
# =========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV Macro F1",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# =========================================
# 7. SELECT BEST MODEL USING CV SCORE
# =========================================

best_model_name = results_df.iloc[0]["Model"]

best_pipeline = trained_pipelines[best_model_name]

print("\n========== BEST MODEL ==========")
print("Best Model:", best_model_name)

# =========================================
# 8. SAVE RESULTS AND BEST PIPELINE
# =========================================

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

joblib.dump(
    best_pipeline,
    "models/model_comparison_best_pipeline.pkl"
)

print("\nComparison results saved:")
print("reports/model_comparison.csv")

print("\nBest pipeline saved:")
print("models/model_comparison_best_pipeline.pkl")

print("\n========== DAY 12 COMPLETED ==========")


import os
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    confusion_matrix
)

# =====================================
# 1. LOAD DATASET
# =====================================

DATA_PATH = "data/processed/Resume_Cleaned.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Automatically identify dataset columns
text_column = "Resume_str" if "Resume_str" in df.columns else "Resume_text"
target_column = "Category"

X = df[text_column].fillna("").astype(str)
y = df[target_column]

# =====================================
# 2. TRAIN-TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# =====================================
# 3. TF-IDF VECTORIZATION
# =====================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF feature shape:", X_train_tfidf.shape)

# =====================================
# 4. STRATIFIED 5-FOLD CROSS VALIDATION
# =====================================

print("\n========== CROSS VALIDATION ==========")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

model = LogisticRegression(
    max_iter=3000,
    class_weight="balanced"
)

cv_scores = []

from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    model,
    X_train_tfidf,
    y_train,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

print("Fold scores:", cv_scores)
print("Mean CV F1:", round(cv_scores.mean(), 4))
print("Standard deviation:", round(cv_scores.std(), 4))

# =====================================
# 5. HYPERPARAMETER TUNING
# =====================================

print("\n========== HYPERPARAMETER TUNING ==========")

parameters = {
    "C": [0.1, 0.5, 1, 2, 5, 10]
}

grid_search = GridSearchCV(
    estimator=LogisticRegression(
        max_iter=3000,
        class_weight="balanced"
    ),
    param_grid=parameters,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_tfidf, y_train)

best_model = grid_search.best_estimator_

print("\nBest Parameters:", grid_search.best_params_)
print("Best CV F1 Score:", round(grid_search.best_score_, 4))

# =====================================
# 6. FINAL MODEL EVALUATION
# =====================================

print("\n========== FINAL MODEL RESULTS ==========")

y_pred = best_model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
weighted_f1 = f1_score(y_test, y_pred, average="weighted")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1, 4))
print("Weighted F1:", round(weighted_f1, 4))

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# =====================================
# 7. SAVE IMPROVED MODEL
# =====================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/resume_classifier.pkl"
)

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

print("\nImproved model saved successfully!")

print("\n========== DAY 11 COMPLETED ==========")

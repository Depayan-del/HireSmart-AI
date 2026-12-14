
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "resume_classifier.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

# Load trained model and vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# Sample resume text
resume_text = """
Python developer with experience in Machine Learning,
Deep Learning, Natural Language Processing, SQL,
Pandas, NumPy, TensorFlow and Scikit-learn.
Developed AI projects and predictive models.
"""

# Convert text into TF-IDF features
resume_vector = vectorizer.transform([resume_text])

# Predict resume category
prediction = model.predict(resume_vector)[0]

# Get top 3 predicted categories
probabilities = model.predict_proba(resume_vector)[0]
top_indices = probabilities.argsort()[-3:][::-1]

print("\n========== RESUME CATEGORY PREDICTION ==========")

print("Predicted Category:", prediction)

print("\nTop 3 Predictions:")

for index in top_indices:
    category = model.classes_[index]
    confidence = probabilities[index] * 100

    print(f"{category}: {confidence:.2f}%")

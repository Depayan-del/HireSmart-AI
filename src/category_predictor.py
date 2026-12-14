
import joblib
from pathlib import Path
from functools import lru_cache


# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Day 13: Best Random Forest pipeline
MODEL_PATH = (
    BASE_DIR
    / "models"
    / "model_comparison_best_pipeline.pkl"
)


@lru_cache(maxsize=1)
def load_category_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Best model pipeline not found: {MODEL_PATH}"
        )

    # Load the complete TF-IDF + Random Forest pipeline
    pipeline = joblib.load(MODEL_PATH)

    return pipeline


def predict_resume_category(resume_text):

    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty.")

    # Load the trained Random Forest pipeline
    model = load_category_model()

    # Predict resume category
    prediction = model.predict([resume_text])[0]

    # Calculate estimated category probabilities
    probabilities = model.predict_proba([resume_text])[0]

    # Get category names
    categories = model.classes_

    # Sort probabilities in descending order
    top_indices = probabilities.argsort()[::-1][:3]

    top_predictions = []

    for index in top_indices:

        top_predictions.append({
            "category": str(categories[index]),
            "confidence": round(
                float(probabilities[index] * 100), 2
            )
        })

    return {
        "predicted_category": str(prediction),
        "top_predictions": top_predictions
    }

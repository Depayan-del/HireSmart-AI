
from functools import lru_cache

from sklearn.metrics.pairwise import cosine_similarity

from src.skill_extractor import extract_skills


# ==========================================
# LOAD AI MODEL ONLY WHEN REQUIRED
# ==========================================

@lru_cache(maxsize=1)
def get_model():

    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading Sentence Transformer on: {device}")

    model = SentenceTransformer(
        "all-MiniLM-L6-v2",
        device=device
    )

    print("AI model loaded successfully!")

    return model


# ==========================================
# SEMANTIC SIMILARITY
# ==========================================

def calculate_semantic_similarity(resume_text, job_text):

    model = get_model()

    embeddings = model.encode(
        [resume_text, job_text],
        convert_to_numpy=True,
        show_progress_bar=False
    )

    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return round(max(0, min(100, float(similarity) * 100)), 2)


# ==========================================
# SKILL MATCHING
# ==========================================

def calculate_skill_match(resume_skills, job_skills):

    matched = [
        skill for skill in job_skills
        if skill in resume_skills
    ]

    missing = [
        skill for skill in job_skills
        if skill not in resume_skills
    ]

    score = (
        len(matched) / len(job_skills) * 100
        if job_skills else 0
    )

    return round(score, 2), matched, missing


# ==========================================
# HYBRID RESUME MATCHING
# ==========================================

def calculate_match(
    resume_text,
    job_description,
    resume_skills=None
):

    resume_text = resume_text or ""
    job_description = job_description or ""

    if not resume_text.strip() or not job_description.strip():

        return {
            "score": 0.0,
            "text_similarity": 0.0,
            "skill_overlap": 0.0,
            "matched_skills": [],
            "missing_skills": [],
            "recommendations": []
        }

    if resume_skills is None:

        resume_skills = extract_skills(
            resume_text
        )["skills"]

    job_skills = extract_skills(
        job_description
    )["skills"]

    semantic_score = calculate_semantic_similarity(
        resume_text,
        job_description
    )

    skill_score, matched, missing = calculate_skill_match(
        resume_skills,
        job_skills
    )

    final_score = (
        semantic_score * 0.65
        + skill_score * 0.35
    )

    recommendations = [
        f"Consider learning or demonstrating {skill}"
        for skill in missing
    ]

    if not missing:

        recommendations.append(
            "Your resume covers all identified job skills."
        )

    return {
        "score": round(final_score, 2),
        "text_similarity": semantic_score,
        "skill_overlap": skill_score,
        "matched_skills": matched,
        "missing_skills": missing,
        "recommendations": recommendations
    }


from src.matcher import calculate_match


def rank_candidates(candidates, job_description):
    """
    Compare multiple candidates against one job description
    and rank them by their final matching score.
    """

    ranked_candidates = []

    for candidate in candidates:

        resume_text = candidate.get("resume_text", "")
        candidate_name = candidate.get("name", "Unknown Candidate")

        # Skip empty resumes
        if not resume_text.strip():
            continue

        # Calculate matching score
        result = calculate_match(
            resume_text,
            job_description
        )

        # Store candidate information and matching results
        candidate_result = {
            "name": candidate_name,
            "score": result["score"],
            "semantic_score": result["text_similarity"],
            "skill_score": result["skill_overlap"],
            "matched_skills": result["matched_skills"],
            "missing_skills": result["missing_skills"],
            "recommendations": result["recommendations"]
        }

        ranked_candidates.append(candidate_result)

    # Sort candidates from highest to lowest score
    ranked_candidates.sort(
        key=lambda candidate: candidate["score"],
        reverse=True
    )

    # Assign ranking positions
    for position, candidate in enumerate(
        ranked_candidates, start=1
    ):
        candidate["rank"] = position

    return ranked_candidates

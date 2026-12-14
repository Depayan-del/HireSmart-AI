"""
HireSmart AI V3.3 - Intelligent Skill Gap Analyzer
"""

import re

SKILL_ALIASES = {
    "python": ["python", "python programming"],
    "java": ["java", "core java"],
    "javascript": ["javascript", "js"],
    "sql": ["sql", "structured query language"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "artificial intelligence": ["artificial intelligence", "ai"],
    "natural language processing": ["natural language processing", "nlp"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch", "torch"],
    "keras": ["keras"],
    "scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "matplotlib": ["matplotlib"],
    "seaborn": ["seaborn"],
    "opencv": ["opencv", "open cv"],
    "spacy": ["spacy"],
    "streamlit": ["streamlit"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "react": ["react", "react.js", "reactjs"],
    "node.js": ["node.js", "nodejs"],
    "mongodb": ["mongodb", "mongo db"],
    "mysql": ["mysql"],
    "postgresql": ["postgresql", "postgres"],
    "git": ["git"],
    "github": ["github"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes"],
    "linux": ["linux"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "excel": ["excel", "microsoft excel"],
    "data analysis": ["data analysis", "data analytics"],
    "data science": ["data science"],
    "computer vision": ["computer vision"],
    "generative ai": ["generative ai", "gen ai", "genai"],
    "large language models": ["large language models", "llm", "llms"],
    "prompt engineering": ["prompt engineering"],
    "communication": ["communication", "communication skills"],
    "teamwork": ["teamwork", "collaboration"],
    "problem solving": ["problem solving", "problem-solving"],
}

SKILL_CATEGORIES = {
    "Programming": ["python", "java", "javascript", "sql"],
    "AI/ML": [
        "machine learning", "deep learning", "artificial intelligence",
        "tensorflow", "pytorch", "keras", "scikit-learn",
        "natural language processing", "computer vision",
        "generative ai", "large language models"
    ],
    "Data Science": [
        "pandas", "numpy", "matplotlib", "seaborn",
        "data analysis", "data science"
    ],
    "Web Development": [
        "html", "css", "react", "node.js", "django",
        "flask", "fastapi", "streamlit"
    ],
    "Database": ["mongodb", "mysql", "postgresql"],
    "Cloud and DevOps": [
        "git", "github", "docker", "kubernetes",
        "linux", "aws", "azure"
    ],
    "Professional Skills": [
        "communication", "teamwork", "problem solving"
    ],
}


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def find_skills(text):
    """Extract known skills with word-boundary matching."""
    normalized = normalize_text(text)
    found = []

    for skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            pattern = r"(?<!\w)" + re.escape(alias.lower()) + r"(?!\w)"
            if re.search(pattern, normalized, re.IGNORECASE):
                found.append(skill)
                break

    return sorted(set(found))


def get_skill_category(skill):
    for category, skills in SKILL_CATEGORIES.items():
        if skill in skills:
            return category
    return "Other"


def get_semantic_suggestions(resume_text, threshold=0.52):
    """Optional suggestions from the existing semantic analyzer."""
    try:
        from src.semantic_skill_analyzer import analyze_resume_skills

        result = analyze_resume_skills(
            resume_text,
            threshold=threshold,
            top_n=40
        )

        suggestions = result.get("semantic_skills", [])
        output = []

        for item in suggestions:
            if not isinstance(item, dict) or not item.get("skill"):
                continue

            output.append({
                "skill": item["skill"],
                "similarity": round(float(item.get("similarity", 0)), 2),
                "evidence": item.get("evidence", ""),
                "verified": False
            })

        return output

    except Exception:
        return []


def build_recommendations(missing_skills, related_skills):
    related_names = {
        normalize_text(item["skill"]) for item in related_skills
    }

    recommendations = []

    for skill in missing_skills:
        if normalize_text(skill) in related_names:
            priority = "Medium"
            message = (
                f"Study {skill} further and demonstrate your ability "
                "through a practical project."
            )
        else:
            priority = "High"
            message = (
                f"Learn {skill}, practise it, and build a project "
                "to demonstrate your knowledge."
            )

        recommendations.append({
            "skill": skill,
            "category": get_skill_category(skill),
            "priority": priority,
            "recommendation": message
        })

    recommendations.sort(
        key=lambda item: (
            0 if item["priority"] == "High" else 1,
            item["skill"]
        )
    )

    return recommendations


def analyze_skill_gap(resume_text, job_description, threshold=0.52):
    """
    Compare candidate skills with job requirements.
    Only exact skill matches count towards coverage.
    """

    if not isinstance(job_description, str) or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    if not 0 <= float(threshold) <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if isinstance(resume_text, str):
        resume_source = resume_text
        candidate_skills = find_skills(resume_text)

    elif isinstance(resume_text, dict):
        resume_source = ""
        entries = resume_text.get(
            "skills", resume_text.get("exact_skills", [])
        )
        candidate_skills = []

        for item in entries:
            if isinstance(item, str):
                candidate_skills.extend(find_skills(item))
            elif isinstance(item, dict):
                verified = item.get(
                    "verified", item.get("type") != "semantic"
                )
                if verified:
                    candidate_skills.extend(
                        find_skills(item.get("skill", ""))
                    )

    elif isinstance(resume_text, (list, tuple, set)):
        resume_source = ""
        candidate_skills = []

        for item in resume_text:
            candidate_skills.extend(find_skills(str(item)))

    else:
        resume_source = ""
        candidate_skills = []

    candidate_skills = sorted(set(candidate_skills))
    required_skills = find_skills(job_description)

    matched_skills = sorted(
        set(required_skills) & set(candidate_skills)
    )

    missing_skills = sorted(
        set(required_skills) - set(candidate_skills)
    )

    semantic_suggestions = (
        get_semantic_suggestions(resume_source, threshold)
        if resume_source else []
    )

    related_skills = []
    seen = set()

    for item in semantic_suggestions:
        skill = item["skill"]
        if skill in missing_skills and skill not in seen:
            related_skills.append(item)
            seen.add(skill)

    total_required = len(required_skills)
    total_matched = len(matched_skills)

    coverage = (
        round(total_matched / total_required * 100, 2)
        if total_required else 0.0
    )

    recommendations = build_recommendations(
        missing_skills, related_skills
    )

    return {
        "required_skills": required_skills,
        "candidate_skills": candidate_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "related_skills": related_skills,
        "total_required_skills": total_required,
        "total_matched_skills": total_matched,
        "total_missing_skills": len(missing_skills),
        "skill_coverage": coverage,
        "skill_coverage_percentage": coverage,
        "recommendations": recommendations,
        "summary": {
            "required": total_required,
            "matched": total_matched,
            "missing": len(missing_skills),
            "coverage_percentage": coverage
        },
        "note": (
            "Only exact verified matches count towards coverage. "
            "Semantic suggestions require human verification."
        )
    }


def calculate_skill_gap(resume_text, job_description, threshold=0.52):
    return analyze_skill_gap(resume_text, job_description, threshold)

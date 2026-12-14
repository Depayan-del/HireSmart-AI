
import re
from functools import lru_cache

import numpy as np
import spacy

from src.matcher import get_model
from src.skill_extractor import extract_skills


# ==========================================
# RESUME TEXT CLEANING
# ==========================================

PLACEHOLDER_PATTERNS = [
    r"\[add[^\]]*\]",
    r"\[insert[^\]]*\]",
    r"\[enter[^\]]*\]",
    r"\[your[^\]]*\]",
    r"\[company[^\]]*\]",
    r"\[college[^\]]*\]",
    r"\badd month,?\s*year\b",
    r"\badd your [a-z ]+\b",
    r"\benter your [a-z ]+\b",
    r"\binsert your [a-z ]+\b",
    r"\bcompany name\b",
    r"\bcollege name\b",
    r"\bname here\b",
    r"\byour name\b",
]


def clean_resume_text(text):

    if not text:
        return ""

    cleaned = text

    # Remove template instructions
    for pattern in PLACEHOLDER_PATTERNS:
        cleaned = re.sub(
            pattern,
            " ",
            cleaned,
            flags=re.IGNORECASE
        )

    # Remove empty brackets
    cleaned = re.sub(r"\[\s*\]", " ", cleaned)

    # Normalize whitespace
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n\s*\n+", "\n", cleaned)

    return cleaned.strip()


# ==========================================
# SPACY NLP MODEL
# ==========================================

@lru_cache(maxsize=1)
def get_nlp():

    try:
        return spacy.load("en_core_web_sm")

    except OSError:
        raise RuntimeError(
            "spaCy English model missing. Run: "
            "python -m spacy download en_core_web_sm"
        )


# ==========================================
# SKILL DESCRIPTIONS
# ==========================================

SKILL_DESCRIPTIONS = {
    "Python": "Python programming, scripting and software development",
    "Java": "Java programming and object oriented development",
    "C++": "C++ programming and system development",
    "JavaScript": "JavaScript programming and web development",
    "TypeScript": "TypeScript and typed JavaScript development",
    "HTML": "HTML web page structure and markup",
    "CSS": "CSS styling and responsive web design",
    "SQL": "SQL database queries and relational database management",
    "MySQL": "MySQL relational database management",
    "PostgreSQL": "PostgreSQL database management",
    "MongoDB": "MongoDB NoSQL database management",
    "Pandas": "Pandas data manipulation and analysis in Python",
    "NumPy": "NumPy numerical computing and array operations",
    "Matplotlib": "Matplotlib data visualization and plotting",
    "Seaborn": "Seaborn statistical data visualization",
    "Scikit-learn": "Scikit-learn machine learning algorithms",
    "TensorFlow": "TensorFlow deep learning framework",
    "PyTorch": "PyTorch neural networks and deep learning",
    "Keras": "Keras neural network development",
    "OpenCV": "OpenCV computer vision and image processing",
    "Machine Learning": "Machine learning and predictive modeling",
    "Deep Learning": "Deep learning and neural networks",
    "NLP": "Natural language processing and text analysis",
    "Generative AI": "Generative artificial intelligence",
    "Large Language Models": "Large language models and LLM applications",
    "Transformers": "Transformer architecture and attention mechanisms",
    "LangChain": "LangChain applications using language models",
    "Flask": "Flask Python web development",
    "Django": "Django Python web framework",
    "FastAPI": "FastAPI Python REST API development",
    "Streamlit": "Streamlit interactive Python applications",
    "REST API": "REST API design and development",
    "Git": "Git version control and source management",
    "Docker": "Docker containers and application deployment",
    "Kubernetes": "Kubernetes container orchestration",
    "Linux": "Linux operating system and shell commands",
    "AWS": "Amazon Web Services cloud computing",
    "Microsoft Azure": "Microsoft Azure cloud computing",
    "Google Cloud": "Google Cloud Platform services",
    "Power BI": "Power BI business intelligence dashboards",
    "Tableau": "Tableau data visualization",
    "Excel": "Microsoft Excel spreadsheet analysis",
    "Jupyter": "Jupyter Notebook interactive programming",
    "Data Structures": "Arrays, linked lists, trees and graphs",
    "Algorithms": "Algorithms and computational problem solving",
    "OOP": "Object oriented programming and classes",
}


# ==========================================
# SENTENCE PROCESSING
# ==========================================

def split_into_sentences(text):

    text = clean_resume_text(text)

    if not text:
        return []

    nlp = get_nlp()

    doc = nlp(text[:100000])

    sentences = []

    for sentence in doc.sents:

        value = sentence.text.strip()

        if len(value) < 5:
            continue

        sentences.append(value)

    return sentences


# ==========================================
# CACHED SKILL EMBEDDINGS
# ==========================================

@lru_cache(maxsize=1)
def get_skill_embeddings():

    model = get_model()

    skill_names = list(SKILL_DESCRIPTIONS.keys())

    descriptions = [
        SKILL_DESCRIPTIONS[skill]
        for skill in skill_names
    ]

    embeddings = model.encode(
        descriptions,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return skill_names, embeddings


# ==========================================
# FIND EXACT SKILL EVIDENCE
# ==========================================

def find_skill_evidence(skill, sentences):

    for sentence in sentences:

        # Reject remaining template instructions
        if re.search(
            r"\[(?:add|insert|enter|your)\b",
            sentence,
            re.IGNORECASE
        ):
            continue

        pattern = (
            r"(?<!\w)"
            + re.escape(skill)
            + r"(?!\w)"
        )

        if re.search(pattern, sentence, re.IGNORECASE):
            return sentence

    return ""


# ==========================================
# ADVANCED RESUME SKILL ANALYSIS
# ==========================================

def analyze_resume_skills(
    resume_text,
    threshold=0.52,
    top_n=25
):

    empty_result = {
        "skills": [],
        "total_skills": 0,
        "exact_skills": [],
        "semantic_skills": []
    }

    if not resume_text or not resume_text.strip():
        return empty_result

    # 1. CLEAN RESUME

    cleaned_text = clean_resume_text(resume_text)

    if not cleaned_text:
        return empty_result

    # 2. EXACT SKILL EXTRACTION

    exact_result = extract_skills(cleaned_text)

    exact_skills = list(dict.fromkeys(
        exact_result.get("skills", [])
    ))

    exact_set = {
        skill.casefold()
        for skill in exact_skills
    }

    # 3. SENTENCE PROCESSING

    sentences = split_into_sentences(cleaned_text)

    if not sentences:

        return {
            "skills": [],
            "total_skills": 0,
            "exact_skills": exact_skills,
            "semantic_skills": []
        }

    sentences = sentences[:150]

    # 4. SEMANTIC ANALYSIS

    model = get_model()

    skill_names, skill_embeddings = get_skill_embeddings()

    sentence_embeddings = model.encode(
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32
    )

    similarity_matrix = np.matmul(
        skill_embeddings,
        sentence_embeddings.T
    )

    semantic_results = []

    # 5. SEMANTIC SKILL MATCHING

    for index, skill in enumerate(skill_names):

        if skill.casefold() in exact_set:
            continue

        best_index = int(
            np.argmax(similarity_matrix[index])
        )

        similarity = float(
            similarity_matrix[index][best_index]
        )

        if similarity < threshold:
            continue

        evidence = sentences[best_index]

        if not evidence.strip():
            continue

        semantic_results.append({
            "skill": skill,
            "similarity": round(similarity * 100, 2),
            "evidence": evidence,
            "type": "Semantic suggestion",
            "verified": False
        })

    semantic_results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    semantic_results = semantic_results[:top_n]

    # 6. EXACT SKILL RESULTS

    final_results = []

    for skill in exact_skills:

        evidence = find_skill_evidence(
            skill,
            sentences
        )

        final_results.append({
            "skill": skill,
            "similarity": None,
            "evidence": evidence,
            "type": "Exact match",
            "verified": True
        })

    # 7. COMBINE RESULTS

    final_results.extend(semantic_results)

    return {
        "skills": final_results,
        "total_skills": len(final_results),
        "exact_skills": exact_skills,
        "semantic_skills": semantic_results
    }

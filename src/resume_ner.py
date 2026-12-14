
import re
from functools import lru_cache

import spacy


# ==========================================
# LOAD PRETRAINED NER MODEL
# ==========================================

@lru_cache(maxsize=1)
def get_ner_model():
    print("Loading spaCy NER model...")

    nlp = spacy.load("en_core_web_sm")

    print("NER model loaded successfully!")

    return nlp


# ==========================================
# COMMON FILTERING RULES
# ==========================================

PLACEHOLDER_PATTERNS = [
    r"\[.*?\]",
    r"\badd\s+(your|a|the)\b",
    r"\benter\s+(your|a|the)\b",
    r"\b(insert|write|replace)\s+(your|a|the)\b",
    r"\byour\s+(name|email|phone|address)\b",
    r"\bmonth,\s*year\b",
    r"\bcompany\s+name\b",
    r"\bcollege\s+name\b",
    r"\bxyz\b",
]

SKILL_OR_TECH_TERMS = {
    "python", "java", "javascript", "c++", "c#", "sql",
    "numpy", "pandas", "tensorflow", "pytorch",
    "scikit-learn", "machine learning", "deep learning",
    "artificial intelligence", "ai", "ml", "nlp",
    "streamlit", "react", "node.js", "html", "css",
    "git", "github", "docker", "aws", "azure",
    "linux", "opencv", "matplotlib", "seaborn",
    "data science", "sentence transformers",
    "pdf", "power bi", "tableau"
}

GENERIC_TERMS = {
    "education", "experience", "skills", "projects",
    "certifications", "achievements", "profile",
    "summary", "objective", "responsibilities",
    "declaration", "personal details", "contact",
    "technical skills", "professional skills",
    "resume", "curriculum vitae", "email", "phone"
}

ORG_BLACKLIST = GENERIC_TERMS | SKILL_OR_TECH_TERMS

ORG_CONTEXT_BLACKLIST = {
    "computer science",
    "software engineering",
    "software engineer",
    "worked",
    "intern",
    "education",
    "experience",
    "bachelor",
    "master",
    "engineering",
    "student",
    "university"
}


# ==========================================
# CLEAN ENTITY
# ==========================================

def clean_entity(value):

    value = re.sub(r"\s+", " ", value or "").strip()
    value = value.strip(" \t\n,;:|")

    if not value or len(value) < 2:
        return ""

    for pattern in PLACEHOLDER_PATTERNS:
        if re.search(pattern, value, re.IGNORECASE):
            return ""

    if re.fullmatch(r"[\d\s.,:/+-]+", value):
        return ""

    if len(value) > 80 or len(value.split()) > 8:
        return ""

    return value


def add_unique(items, value):

    value = clean_entity(value)

    if not value:
        return

    if value.casefold() not in {
        item.casefold() for item in items
    }:
        items.append(value)


# ==========================================
# EMAIL EXTRACTION
# ==========================================

def extract_email(text):

    pattern = (
        r"\b[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    matches = re.findall(
        pattern,
        text or "",
        re.IGNORECASE
    )

    return list(dict.fromkeys(
        email.lower() for email in matches
    ))


# ==========================================
# PHONE NUMBER EXTRACTION
# ==========================================

def extract_phone(text):

    pattern = (
        r"(?<!\w)"
        r"(?:\+?\d{1,3}[\s.-]?)?"
        r"(?:\(?\d{2,5}\)?[\s.-]?)?"
        r"\d{3,5}[\s.-]?\d{3,5}"
        r"(?!\w)"
    )

    matches = re.findall(pattern, text or "")

    valid_numbers = []
    seen_digits = set()

    for number in matches:

        digits = re.sub(r"\D", "", number)

        if not 10 <= len(digits) <= 15:
            continue

        if digits in seen_digits:
            continue

        seen_digits.add(digits)
        valid_numbers.append(number.strip())

    return valid_numbers


# ==========================================
# CANDIDATE NAME EXTRACTION
# ==========================================

def extract_candidate_name(text):

    if not text:
        return []

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
    ]

    email_pattern = re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    excluded = {
        "resume", "curriculum vitae", "profile",
        "email", "phone", "contact", "objective",
        "education", "experience", "skills",
        "projects", "linkedin", "github"
    }

    nlp = get_ner_model()

    # Candidate names are commonly near the top.
    for line in lines[:12]:

        candidate = email_pattern.sub("", line)

        candidate = re.sub(
            r"\+?\d[\d\s().-]{7,}",
            "",
            candidate
        )

        candidate = re.sub(
            r"\b(name|email|phone|mobile|address)\s*[:\-]",
            "",
            candidate,
            flags=re.IGNORECASE
        )

        candidate = candidate.strip(" ,|:-")

        if not candidate or len(candidate) > 60:
            continue

        if candidate.casefold() in excluded:
            continue

        doc = nlp(candidate)

        for entity in doc.ents:

            if entity.label_ != "PERSON":
                continue

            name = clean_entity(entity.text)

            if (
                name
                and len(name.split()) >= 2
                and not any(char.isdigit() for char in name)
                and name.casefold() not in excluded
            ):
                return [name]

    return []


# ==========================================
# EDUCATION EXTRACTION
# ==========================================

EDUCATION_KEYWORDS = [
    "B.Tech", "B.E.", "B.Sc", "BCA",
    "M.Tech", "M.E.", "M.Sc", "MCA",
    "MBA", "PhD", "Bachelor", "Master",
    "Computer Science", "Artificial Intelligence",
    "Machine Learning", "Information Technology",
    "Electronics", "Mechanical Engineering",
    "Electrical Engineering", "Data Science"
]


def extract_education(text):

    found = []

    for keyword in EDUCATION_KEYWORDS:

        pattern = (
            r"(?<!\w)"
            + re.escape(keyword)
            + r"(?!\w)"
        )

        if re.search(pattern, text or "", re.IGNORECASE):
            add_unique(found, keyword)

    return found


# ==========================================
# JOB TITLE EXTRACTION
# ==========================================

JOB_TITLES = [
    "Software Engineer",
    "Software Developer",
    "Python Developer",
    "Java Developer",
    "Data Scientist",
    "Data Analyst",
    "Machine Learning Engineer",
    "AI Engineer",
    "Artificial Intelligence Engineer",
    "Deep Learning Engineer",
    "NLP Engineer",
    "Computer Vision Engineer",
    "Web Developer",
    "Frontend Developer",
    "Backend Developer",
    "Full Stack Developer",
    "Project Manager",
    "Business Analyst",
    "System Administrator",
    "Cloud Engineer",
    "DevOps Engineer",
    "Database Administrator",
    "Research Scientist",
    "Research Analyst",
    "UI Designer",
    "UX Designer",
    "Software Tester",
    "QA Engineer",
    "Data Engineer",
    "MLOps Engineer",
    "Application Developer",
    "Associate Software Engineer",
    "Junior Software Developer",
    "Senior Software Engineer",
    "Intern",
    "Software Engineering Intern",
    "Machine Learning Intern",
    "Data Science Intern"
]


def extract_job_titles(text):

    found = []

    # Match longer titles first.
    for title in sorted(
        JOB_TITLES,
        key=len,
        reverse=True
    ):

        pattern = (
            r"(?<!\w)"
            + re.escape(title)
            + r"(?!\w)"
        )

        if re.search(pattern, text or "", re.IGNORECASE):
            add_unique(found, title)

    # Remove shorter overlapping titles.
    final_titles = []

    for title in found:

        is_duplicate = any(
            title.casefold() in existing.casefold()
            and title.casefold() != existing.casefold()
            for existing in found
        )

        if not is_duplicate:
            final_titles.append(title)

    return final_titles


# ==========================================
# NAMED ENTITY RECOGNITION
# ==========================================

def extract_named_entities(text):

    entities = {
        "persons": [],
        "organizations": [],
        "locations": [],
        "dates": [],
        "other_entities": []
    }

    if not text or not text.strip():
        return entities

    nlp = get_ner_model()

    doc = nlp(text[:100000])

    label_mapping = {
        "PERSON": "persons",
        "ORG": "organizations",
        "GPE": "locations",
        "LOC": "locations",
        "DATE": "dates",
        "FAC": "other_entities",
        "PRODUCT": "other_entities"
    }

    for entity in doc.ents:

        value = clean_entity(entity.text)

        if not value:
            continue

        normalized = value.casefold()
        key = label_mapping.get(entity.label_)

        if not key:
            continue

        # Candidate name is extracted separately.
        if key == "persons":
            continue

        if normalized in GENERIC_TERMS:
            continue

        # Organization filtering.
        if key == "organizations":

            words = set(normalized.split())

            if normalized in ORG_BLACKLIST:
                continue

            if words.intersection(ORG_CONTEXT_BLACKLIST):
                continue

            if len(words) > 6:
                continue

        # Location filtering.
        if key == "locations":

            if normalized in SKILL_OR_TECH_TERMS:
                continue

        add_unique(entities[key], value)

    return entities


# ==========================================
# COMPLETE RESUME INFORMATION ANALYSIS
# ==========================================

def analyze_resume_information(resume_text):

    empty_result = {
        "name": [],
        "emails": [],
        "phones": [],
        "organizations": [],
        "locations": [],
        "dates": [],
        "education": [],
        "job_titles": [],
        "other_entities": []
    }

    if not resume_text or not resume_text.strip():
        return empty_result

    entities = extract_named_entities(resume_text)

    return {
        "name": extract_candidate_name(resume_text),
        "emails": extract_email(resume_text),
        "phones": extract_phone(resume_text),
        "organizations": entities["organizations"],
        "locations": entities["locations"],
        "dates": entities["dates"],
        "education": extract_education(resume_text),
        "job_titles": extract_job_titles(resume_text),
        "other_entities": entities["other_entities"]
    }

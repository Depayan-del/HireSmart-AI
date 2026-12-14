
import re

SKILL_ALIASES = {
    "Python": ["python", "python3", "python 3"],
    "Java": ["java"],
    "C": ["c programming", "programming in c"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "c sharp"],
    "JavaScript": ["javascript", "js", "ecmascript"],
    "TypeScript": ["typescript"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "SQL": ["sql", "structured query language"],
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb", "mongo db"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],
    "Scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Keras": ["keras"],
    "OpenCV": ["opencv"],
    "NLP": ["natural language processing", "nlp"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "Generative AI": ["generative ai", "genai"],
    "Large Language Models": ["large language models", "large language model", "llm", "llms"],
    "Transformers": ["transformers"],
    "LangChain": ["langchain"],
    "Flask": ["flask"],
    "Django": ["django"],
    "FastAPI": ["fastapi", "fast api"],
    "Streamlit": ["streamlit"],
    "REST API": ["rest api", "restful api", "rest apis"],
    "Git": ["git", "github", "gitlab"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Linux": ["linux"],
    "AWS": ["amazon web services", "aws"],
    "Microsoft Azure": ["microsoft azure", "azure"],
    "Google Cloud": ["google cloud", "gcp"],
    "Power BI": ["power bi"],
    "Tableau": ["tableau"],
    "Excel": ["microsoft excel", "excel"],
    "Jupyter": ["jupyter", "jupyter notebook"],
    "Data Structures": ["data structures", "data structure", "dsa"],
    "Algorithms": ["algorithms", "algorithm"],
    "OOP": ["object oriented programming", "oop"]
}

CATEGORIES = {
    "Programming Languages": [
        "Python", "Java", "C", "C++", "C#",
        "JavaScript", "TypeScript"
    ],
    "Web Development": [
        "HTML", "CSS", "Flask", "Django",
        "FastAPI", "Streamlit", "REST API"
    ],
    "Databases": [
        "SQL", "MySQL", "PostgreSQL", "MongoDB"
    ],
    "Data Science & ML": [
        "Pandas", "NumPy", "Matplotlib", "Seaborn",
        "Scikit-learn", "TensorFlow", "PyTorch",
        "Keras", "OpenCV", "Machine Learning",
        "Deep Learning"
    ],
    "AI & NLP": [
        "NLP", "Generative AI", "Large Language Models",
        "Transformers", "LangChain"
    ],
    "Tools & Platforms": [
        "Git", "Docker", "Kubernetes", "Linux",
        "AWS", "Microsoft Azure", "Google Cloud",
        "Power BI", "Tableau", "Excel", "Jupyter"
    ],
    "Computer Science": [
        "Data Structures", "Algorithms", "OOP"
    ]
}


def contains_term(text, term):
    pattern = r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def extract_skills(text):

    text = text or ""
    found = []
    matched_aliases = {}

    for canonical, aliases in SKILL_ALIASES.items():

        hits = [
            alias for alias in aliases
            if contains_term(text, alias)
        ]

        if hits:
            found.append(canonical)
            matched_aliases[canonical] = hits

    by_category = {}

    for category, category_skills in CATEGORIES.items():

        selected = [
            skill for skill in category_skills
            if skill in found
        ]

        if selected:
            by_category[category] = selected

    return {
        "skills": found,
        "by_category": by_category,
        "matched_aliases": matched_aliases
    }

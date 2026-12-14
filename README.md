# HireSmart AI — Day 1 Starter

A first prototype for an AI-assisted resume screening and job-description matching platform.

## Day 1 features
- Upload a selectable-text PDF resume.
- Extract PDF text with PyMuPDF.
- Detect a starter list of technical skills.
- Compare resume text and job description with TF-IDF + cosine similarity.
- Display a preliminary similarity score and matching/missing skills.

## Requirements
- Python 3.11 or newer
- pip

## Setup (Windows PowerShell)

```powershell
cd HireSmart-AI-Day1
py -3.11 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If `py -3.11` is unavailable, use `python -m venv .venv` with an installed supported Python version.

## Setup (macOS/Linux)

```bash
cd HireSmart-AI-Day1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```text
HireSmart-AI-Day1/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── src/
    ├── __init__.py
    ├── pdf_parser.py
    ├── skill_extractor.py
    └── matcher.py
```

## Important limitations
- The skill dictionary is small and rule-based at this stage.
- TF-IDF measures text overlap, not a candidate's true ability or hiring probability.
- Scanned/image-only PDFs need OCR, which is not included in Day 1.
- Do not use this prototype to make automatic hiring decisions. Recruiters must review the original resume and assess candidates fairly.

## Planned next stages
- Pretrained Sentence Transformers for semantic matching.
- Better skill/entity extraction.
- A labelled dataset and a clearly defined supervised ML task.
- Model evaluation, cross-validation, and explainability.
- Candidate/job database, authentication, reports, and interview module.

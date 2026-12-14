import re
import unicodedata


def preprocess_text(text: str) -> dict:
    """Normalize extracted resume text and return basic text statistics."""
    if not isinstance(text, str):
        text = str(text or "")

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\x00", " ")
    cleaned = re.sub(r"[\u200b-\u200f\uFEFF]", "", cleaned)
    cleaned = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = cleaned.strip()

    words = re.findall(r"\b[\w+#.]+\b", cleaned)
    return {
        "cleaned_text": cleaned,
        "word_count": len(words),
        "character_count": len(cleaned),
        "line_count": len(cleaned.splitlines()) if cleaned else 0,
    }


def clean_resume_text(text: str) -> str:
    """Clean resume text consistently for both dataset training and PDF inference."""
    if text is None:
        return ""
    text = str(text)
    if text.lower() == "nan":
        return ""

    # Strip page markers inserted by pdf_parser.extract_pdf_text
    text = re.sub(r"---\s*PAGE\s+\d+\s*---", " ", text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s@.+#/-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

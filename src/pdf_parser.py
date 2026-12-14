import pymupdf


def extract_pdf_text(pdf_bytes: bytes) -> dict:
    """Extract text from an uploaded PDF file."""

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    pages_text = []
    empty_pages = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        page_count = len(document)

        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text") or ""

            if not page_text.strip():
                empty_pages.append(page_number)

            pages_text.append(
                f"\n--- PAGE {page_number} ---\n{page_text}"
            )

    return {
        "text": "\n".join(pages_text).strip(),
        "page_count": page_count,
        "empty_pages": empty_pages
    }
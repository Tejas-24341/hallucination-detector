"""Extract plain text from PDF bytes using PyMuPDF."""
import fitz


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract and clean text from all pages of a PDF."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages: list[str] = []

    for page in doc:
        text = page.get_text()
        cleaned = " ".join(text.split())
        if cleaned:
            pages.append(cleaned)

    doc.close()
    return "\n\n".join(pages)

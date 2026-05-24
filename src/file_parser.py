"""Extract plain text from PDF, DOCX and TXT uploads."""
from __future__ import annotations

import io


def read_pdf(file_bytes: bytes) -> str:
    from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(file_bytes))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(parts)


def read_docx(file_bytes: bytes) -> str:
    import docx  # python-docx

    document = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs)


def read_txt(file_bytes: bytes) -> str:
    for enc in ("utf-8", "latin-1"):
        try:
            return file_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="ignore")


def parse_uploaded_file(name: str, file_bytes: bytes) -> str:
    """Dispatch on extension."""
    lower = name.lower()
    if lower.endswith(".pdf"):
        return read_pdf(file_bytes)
    if lower.endswith(".docx"):
        return read_docx(file_bytes)
    if lower.endswith(".txt"):
        return read_txt(file_bytes)
    raise ValueError(f"Unsupported file type: {name}")

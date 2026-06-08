from __future__ import annotations

from pathlib import Path

from docx import Document
from pypdf import PdfReader

from standard_assistant.types import DocumentPage


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def load_pdf_pages(pdf_path: str | Path) -> list[DocumentPage]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(str(path))
    pages: list[DocumentPage] = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(DocumentPage(page_number=index, text=text))
    return pages


def load_docx_pages(docx_path: str | Path, max_chars_per_page: int = 3500) -> list[DocumentPage]:
    path = Path(docx_path)
    if not path.exists():
        raise FileNotFoundError(f"DOCX not found: {path}")

    document = Document(str(path))
    blocks: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            blocks.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    pages: list[DocumentPage] = []
    buffer: list[str] = []
    current_size = 0
    page_number = 1
    for block in blocks:
        if current_size + len(block) > max_chars_per_page and buffer:
            pages.append(DocumentPage(page_number=page_number, text="\n".join(buffer)))
            page_number += 1
            buffer = []
            current_size = 0
        buffer.append(block)
        current_size += len(block)

    if buffer:
        pages.append(DocumentPage(page_number=page_number, text="\n".join(buffer)))
    return pages


def load_text_pages(text_path: str | Path, max_chars_per_page: int = 3500) -> list[DocumentPage]:
    path = Path(text_path)
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")

    text = path.read_text(encoding="utf-8", errors="ignore")
    pages: list[DocumentPage] = []
    for index, start in enumerate(range(0, len(text), max_chars_per_page), start=1):
        pages.append(DocumentPage(page_number=index, text=text[start : start + max_chars_per_page]))
    return pages


def load_document_pages(path: str | Path) -> list[DocumentPage]:
    file_path = Path(path)
    extension = file_path.suffix.lower()
    if extension == ".pdf":
        return load_pdf_pages(file_path)
    if extension == ".docx":
        return load_docx_pages(file_path)
    if extension in {".txt", ".md"}:
        return load_text_pages(file_path)
    if extension == ".doc":
        raise ValueError(
            f"Legacy .doc is not supported directly: {file_path}. Convert it to .docx first."
        )
    raise ValueError(f"Unsupported document type: {file_path}")

from __future__ import annotations

import re

from standard_assistant.types import DocumentChunk, DocumentPage

SECTION_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+){0,6})\s+(.{3,120})\s*$")


def _guess_section(line: str) -> tuple[str, str] | None:
    match = SECTION_PATTERN.match(line.strip())
    if not match:
        return None
    section_id, title = match.groups()
    if title.lower().startswith(("figure", "table")):
        return None
    return section_id, title.strip()


def chunk_pages(
    pages: list[DocumentPage],
    document_id: str,
    document_title: str,
    source_file: str,
    release: str,
    version: str,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    current_section = "unknown"
    current_title = "unknown"

    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        page_text_parts: list[str] = []
        for line in lines:
            section = _guess_section(line)
            if section:
                current_section, current_title = section
            page_text_parts.append(line)

        page_text = "\n".join(page_text_parts)
        start = 0
        part = 0
        while start < len(page_text):
            end = min(start + chunk_size_chars, len(page_text))
            text = page_text[start:end].strip()
            if text:
                chunk_id = f"{document_id}-p{page.page_number}-c{part}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=text,
                        metadata={
                            "document_id": document_id,
                            "document_title": document_title,
                            "source_file": source_file,
                            "release": release,
                            "version": version,
                            "page": page.page_number,
                            "section": current_section,
                            "section_title": current_title,
                            "chunk_part": part,
                        },
                    )
                )
            if end == len(page_text):
                break
            start = max(0, end - chunk_overlap_chars)
            part += 1
    return chunks

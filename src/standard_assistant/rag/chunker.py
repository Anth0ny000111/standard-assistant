from __future__ import annotations

import re

from standard_assistant.types import DocumentChunk, DocumentPage

SECTION_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+){0,6})\s+(.{3,120})\s*$")
MIN_SECTION_TITLE_CHARS = 3


def _guess_section(line: str) -> tuple[str, str] | None:
    match = SECTION_PATTERN.match(line.strip())
    if not match:
        return None
    section_id, title = match.groups()
    cleaned_title = title.strip()
    if len(cleaned_title) < MIN_SECTION_TITLE_CHARS:
        return None
    if cleaned_title.lower().startswith(("figure", "table")):
        return None
    return section_id, cleaned_title


def _iter_section_blocks(
    pages: list[DocumentPage],
) -> list[tuple[str, str, int, int, str]]:
    blocks: list[tuple[str, str, int, int, str]] = []
    current_section = "unknown"
    current_title = "unknown"
    current_start_page = pages[0].page_number if pages else 1
    current_end_page = current_start_page
    current_lines: list[str] = []

    def flush() -> None:
        text = "\n".join(current_lines).strip()
        if text:
            blocks.append(
                (
                    current_section,
                    current_title,
                    current_start_page,
                    current_end_page,
                    text,
                )
            )

    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        for line in lines:
            section = _guess_section(line)
            if section and current_lines:
                flush()
                current_lines = []
                current_start_page = page.page_number
            if section:
                current_section, current_title = section
            current_end_page = page.page_number
            current_lines.append(line)

    flush()
    return blocks


def _split_text(text: str, chunk_size_chars: int, chunk_overlap_chars: int) -> list[str]:
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be positive")
    safe_overlap = max(0, min(chunk_overlap_chars, chunk_size_chars - 1))

    chunks: list[str] = []
    start = 0
    while start < len(text):
        hard_end = min(start + chunk_size_chars, len(text))
        end = hard_end
        if hard_end < len(text):
            paragraph_break = text.rfind("\n\n", start, hard_end)
            line_break = text.rfind("\n", start, hard_end)
            sentence_break = max(
                text.rfind(".", start, hard_end),
                text.rfind("。", start, hard_end),
                text.rfind(";", start, hard_end),
                text.rfind("；", start, hard_end),
            )
            candidates = [paragraph_break, line_break, sentence_break]
            best_break = max(candidates)
            if best_break > start + int(chunk_size_chars * 0.45):
                end = best_break + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - safe_overlap)
    return chunks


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

    for section_index, (
        section_id,
        section_title,
        start_page,
        end_page,
        section_text,
    ) in enumerate(_iter_section_blocks(pages)):
        section_chunks = _split_text(
            section_text,
            chunk_size_chars=chunk_size_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )
        for part, text in enumerate(section_chunks):
            chunk_id = f"{document_id}-s{section_index}-c{part}"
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
                        "page": start_page,
                        "page_start": start_page,
                        "page_end": end_page,
                        "section": section_id,
                        "section_title": section_title,
                        "section_index": section_index,
                        "chunk_part": part,
                    },
                )
            )
    return chunks

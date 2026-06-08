from __future__ import annotations

import re
from pathlib import Path

from standard_assistant.types import DocumentScope


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _aliases_for_source_file(source_file: str) -> set[str]:
    path = Path(source_file)
    stem = path.stem
    normalized_stem = _normalize(stem)
    aliases = {
        _normalize(source_file),
        normalized_stem,
        normalized_stem.replace("ts", ""),
    }

    standard_match = re.search(r"(?:ts)?[_\-\s.]*(\d{2})[_\-\s.]*(\d{3})", stem.lower())
    if standard_match:
        series, number = standard_match.groups()
        aliases.update(
            {
                f"{series}{number}",
                f"ts{series}{number}",
                f"{series}.{number}",
                f"ts{series}.{number}",
                f"{series}_{number}",
                f"ts_{series}_{number}",
            }
        )
    return {alias for alias in aliases if alias}


def select_document_scope(question: str, source_files: list[str]) -> DocumentScope:
    if not source_files:
        return DocumentScope(mode="none", source_files=[], reason="向量库中尚未发现可检索文档。")

    normalized_question = _normalize(question)
    matched_files: list[str] = []
    for source_file in source_files:
        aliases = _aliases_for_source_file(source_file)
        if any(alias and alias in normalized_question for alias in aliases):
            matched_files.append(source_file)

    if matched_files:
        return DocumentScope(
            mode="selected",
            source_files=matched_files,
            reason="问题中出现了可匹配的文件名、标准号或文档 ID，因此只检索匹配文档。",
        )

    return DocumentScope(
        mode="all",
        source_files=source_files,
        reason="问题没有明确指定文档，因此在当前知识库全部文档中检索。",
    )

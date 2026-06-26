from __future__ import annotations

import re

from standard_assistant.rag.retriever import ChromaRetriever
from standard_assistant.types import QuestionType, RetrievedChunk

SECTION_PATTERN = re.compile(r"\b\d+(?:\.\d+){1,6}\b")
STANDARD_PATTERN = re.compile(r"\b(?:ts\s*)?(\d{2})[\s._-]*(\d{3})\b", re.IGNORECASE)


def _standard_aliases(question: str) -> str:
    aliases: list[str] = []
    for series, number in STANDARD_PATTERN.findall(question):
        aliases.extend(
            [
                f"TS {series}.{number}",
                f"TS_{series}_{number}",
                f"{series}{number}",
            ]
        )
    return " ".join(aliases)


def _section_hints(question: str) -> str:
    sections = SECTION_PATTERN.findall(question)
    if not sections:
        return ""
    return " ".join(f"section {section} clause {section}" for section in sections)


def build_retrieval_query(question: str, question_type: QuestionType) -> str:
    hints = {
        QuestionType.DEFINITION: "definition meaning terminology abbreviation network function",
        QuestionType.ARCHITECTURE: "architecture network function interface reference point service based architecture",
        QuestionType.SECTION_LOOKUP: "section clause title scope normative text",
        QuestionType.COMPARISON: "function responsibility difference relationship compare versus",
        QuestionType.PROCEDURE: "architecture principle procedure overview registration pdu session TS 23.501 TS 23.502",
        QuestionType.OUT_OF_SCOPE: "",
    }
    parts = [
        question,
        _standard_aliases(question),
        _section_hints(question),
        hints.get(question_type, ""),
    ]
    return "\n".join(part for part in parts if part).strip()


def retrieve_context(
    question: str,
    question_type: QuestionType,
    retriever: ChromaRetriever,
    top_k: int,
    source_files: list[str] | None = None,
) -> list[RetrievedChunk]:
    query = build_retrieval_query(question, question_type)
    return retriever.retrieve(query=query, top_k=top_k, source_files=source_files)

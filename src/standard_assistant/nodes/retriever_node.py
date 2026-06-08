from __future__ import annotations

from standard_assistant.rag.retriever import ChromaRetriever
from standard_assistant.types import QuestionType, RetrievedChunk


def build_retrieval_query(question: str, question_type: QuestionType) -> str:
    hints = {
        QuestionType.DEFINITION: "definition meaning terminology",
        QuestionType.ARCHITECTURE: "architecture network function interface service based architecture",
        QuestionType.SECTION_LOOKUP: "section clause title scope",
        QuestionType.COMPARISON: "function responsibility difference relationship",
        QuestionType.PROCEDURE: "architecture principle procedure overview TS 23.501 TS 23.502",
        QuestionType.OUT_OF_SCOPE: "",
    }
    return f"{question}\n{hints.get(question_type, '')}".strip()


def retrieve_context(
    question: str,
    question_type: QuestionType,
    retriever: ChromaRetriever,
    top_k: int,
    source_files: list[str] | None = None,
) -> list[RetrievedChunk]:
    query = build_retrieval_query(question, question_type)
    return retriever.retrieve(query=query, top_k=top_k, source_files=source_files)

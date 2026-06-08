from dataclasses import dataclass
from enum import Enum


class QuestionType(str, Enum):
    DEFINITION = "definition"
    ARCHITECTURE = "architecture"
    SECTION_LOOKUP = "section_lookup"
    COMPARISON = "comparison"
    PROCEDURE = "procedure"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True)
class DocumentPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    metadata: dict


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    metadata: dict
    distance: float | None = None


@dataclass(frozen=True)
class DocumentScope:
    mode: str
    source_files: list[str]
    reason: str


@dataclass(frozen=True)
class AgentResult:
    question: str
    question_type: QuestionType
    document_scope: DocumentScope
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    warnings: list[str]

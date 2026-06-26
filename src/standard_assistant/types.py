from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class HarnessStep:
    name: str
    inputs: dict
    outputs: dict
    duration_ms: float
    status: str = "ok"
    error: str | None = None


@dataclass(frozen=True)
class HarnessLLMCall:
    provider: str
    model: str
    system_prompt_chars: int
    user_prompt_chars: int
    response_chars: int
    duration_ms: float
    error: str | None = None


@dataclass(frozen=True)
class HarnessRetrieval:
    question_type: QuestionType
    document_scope: DocumentScope
    query: str
    chunks: list[RetrievedChunk]
    trace: list[HarnessStep]


@dataclass(frozen=True)
class HarnessRun:
    result: AgentResult
    trace: list[HarnessStep]
    llm_calls: list[HarnessLLMCall] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

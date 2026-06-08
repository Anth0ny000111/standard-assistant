from __future__ import annotations

from standard_assistant.types import DocumentScope, QuestionType, RetrievedChunk


def _scope_contains_23502(document_scope: DocumentScope | None) -> bool:
    if not document_scope:
        return False
    joined = " ".join(document_scope.source_files).lower()
    normalized = joined.replace("_", "").replace("-", "").replace(".", "")
    return "23502" in normalized


def build_warnings(
    question_type: QuestionType,
    chunks: list[RetrievedChunk],
    min_context_chars: int,
    document_scope: DocumentScope | None = None,
) -> list[str]:
    warnings: list[str] = []
    total_chars = sum(len(chunk.text) for chunk in chunks)
    if not chunks or total_chars < min_context_chars:
        warnings.append("检索上下文较少，当前回答置信度应视为较低。")
    if question_type == QuestionType.PROCEDURE and not _scope_contains_23502(document_scope):
        warnings.append(
            "该问题属于流程/步骤类。如果当前检索范围不包含 TS 23.502，详细过程可能依据不足。"
        )
    if document_scope and document_scope.mode == "all" and len(document_scope.source_files) > 1:
        warnings.append("问题未明确指定文档，当前答案来自多文件联合检索，建议关注引用来源。")
    return warnings

from __future__ import annotations

from pathlib import Path

from standard_assistant.llm.base import LLMProvider
from standard_assistant.types import QuestionType, RetrievedChunk


def _format_context(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        source = (
            f"[{index}] {meta.get('document_id', 'unknown')}, "
            f"file {meta.get('source_file', 'unknown')}, "
            f"section {meta.get('section', 'unknown')} "
            f"{meta.get('section_title', '')}, page {meta.get('page', 'unknown')}"
        )
        parts.append(f"{source}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)


def _format_history(history: list[dict[str, str]] | None, max_turns: int = 6) -> str:
    if not history:
        return "无"
    recent = history[-max_turns * 2 :]
    lines: list[str] = []
    for item in recent:
        role = item.get("role", "unknown")
        content = item.get("content", "")
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "无"


def generate_answer(
    question: str,
    question_type: QuestionType,
    chunks: list[RetrievedChunk],
    llm: LLMProvider,
    prompts_dir: str | Path,
    history: list[dict[str, str]] | None = None,
) -> str:
    prompts_path = Path(prompts_dir)
    system_prompt = (prompts_path / "system.md").read_text(encoding="utf-8")
    template = (prompts_path / "answer_with_citation.md").read_text(encoding="utf-8")
    user_prompt = template.format(
        question_type=question_type.value,
        question=question,
        history=_format_history(history),
        context=_format_context(chunks),
    )
    return llm.generate(system_prompt=system_prompt, user_prompt=user_prompt)

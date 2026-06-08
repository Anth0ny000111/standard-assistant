from __future__ import annotations

from standard_assistant.types import QuestionType


def classify_question(question: str) -> QuestionType:
    text = question.lower()

    section_terms = ["哪一章", "哪个章节", "章节", "条款", "section", "clause", "where"]
    comparison_terms = ["区别", "差异", "对比", "比较", "compare", "difference", "vs", "versus"]
    procedure_terms = ["流程", "步骤", "过程", "procedure", "step", "call flow", "信令"]
    architecture_terms = [
        "架构",
        "关系",
        "接口",
        "网元",
        "功能",
        "architecture",
        "interface",
        "reference point",
        "network function",
    ]
    definition_terms = ["是什么", "定义", "含义", "what is", "define", "definition", "meaning"]

    if any(term in text for term in section_terms):
        return QuestionType.SECTION_LOOKUP
    if any(term in text for term in comparison_terms):
        return QuestionType.COMPARISON
    if any(term in text for term in procedure_terms):
        return QuestionType.PROCEDURE
    if any(term in text for term in architecture_terms):
        return QuestionType.ARCHITECTURE
    if any(term in text for term in definition_terms):
        return QuestionType.DEFINITION
    return QuestionType.DEFINITION

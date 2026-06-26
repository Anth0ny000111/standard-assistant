from __future__ import annotations

from standard_assistant.harness import AssistantHarness
from standard_assistant.types import AgentResult, HarnessRun


class StandardAssistantAgent:
    def __init__(self, config: dict) -> None:
        self.harness = AssistantHarness(config)

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> AgentResult:
        return self.run(question=question, history=history).result

    def run(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> HarnessRun:
        return self.harness.run(question=question, history=history)

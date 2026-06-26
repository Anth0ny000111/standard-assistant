from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from standard_assistant.config import load_config
from standard_assistant.harness import AssistantHarness
from standard_assistant.nodes.classifier import classify_question
from standard_assistant.nodes.document_router import select_document_scope


@dataclass(frozen=True)
class EvalCaseResult:
    id: str
    question: str
    type_ok: bool | None
    route_ok: bool | None
    retrieval_ok: bool | None
    actual_type: str
    actual_scope_files: list[str]
    retrieved_sections: list[str]
    retrieved_sources: list[str]


def _load_cases(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Eval file must contain a JSON list")
    return data


def _matches_expected_sources(actual: list[str], expected: list[str] | None) -> bool | None:
    if not expected:
        return None
    actual_set = set(actual)
    return all(source in actual_set for source in expected)


def _matches_expected_sections(actual: list[str], expected: list[str] | None) -> bool | None:
    if not expected:
        return None
    actual_set = set(actual)
    return any(section in actual_set for section in expected)


def _score(values: list[bool | None]) -> str:
    scored = [value for value in values if value is not None]
    if not scored:
        return "n/a"
    passed = sum(1 for value in scored if value)
    return f"{passed}/{len(scored)} ({passed / len(scored):.1%})"


def run_eval(config_path: str, eval_path: Path, skip_retrieval: bool) -> list[EvalCaseResult]:
    config = load_config(config_path)
    harness = None if skip_retrieval else AssistantHarness(config)
    source_files = harness.retriever.list_source_files() if harness else []
    results: list[EvalCaseResult] = []

    for case in _load_cases(eval_path):
        question = str(case["question"])
        case_id = str(case.get("id", question[:24]))
        question_type = classify_question(question)
        scope = select_document_scope(question, source_files)

        chunks = []
        if harness:
            retrieval = harness.retrieve(question)
            question_type = retrieval.question_type
            scope = retrieval.document_scope
            chunks = retrieval.chunks

        retrieved_sections = [
            str(chunk.metadata.get("section", "unknown")) for chunk in chunks
        ]
        retrieved_sources = [
            str(chunk.metadata.get("source_file", "unknown")) for chunk in chunks
        ]
        expected_type = case.get("expected_type")
        expected_scope_files = case.get("expected_scope_files") or case.get("expected_docs")
        expected_sections = case.get("expected_sections")

        results.append(
            EvalCaseResult(
                id=case_id,
                question=question,
                type_ok=question_type.value == expected_type if expected_type else None,
                route_ok=_matches_expected_sources(scope.source_files, expected_scope_files),
                retrieval_ok=_matches_expected_sections(retrieved_sections, expected_sections),
                actual_type=question_type.value,
                actual_scope_files=scope.source_files,
                retrieved_sections=retrieved_sections,
                retrieved_sources=retrieved_sources,
            )
        )
    return results


def print_report(results: list[EvalCaseResult]) -> None:
    print("Eval summary")
    print(f"- classification: {_score([result.type_ok for result in results])}")
    print(f"- routing: {_score([result.route_ok for result in results])}")
    print(f"- retrieval: {_score([result.retrieval_ok for result in results])}")
    print()
    for result in results:
        print(f"{result.id}: {result.question}")
        print(f"  type={result.actual_type} ok={result.type_ok}")
        print(f"  scope={result.actual_scope_files} ok={result.route_ok}")
        if result.retrieved_sections:
            print(f"  sections={result.retrieved_sections} ok={result.retrieval_ok}")
            print(f"  sources={result.retrieved_sources}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standard-assistant eval cases")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--evals", default="evals/questions.json", help="Path to eval JSON")
    parser.add_argument(
        "--skip-retrieval",
        action="store_true",
        help="Only evaluate classifier and router; does not require embeddings.",
    )
    args = parser.parse_args()

    results = run_eval(
        config_path=args.config,
        eval_path=Path(args.evals),
        skip_retrieval=args.skip_retrieval,
    )
    print_report(results)


if __name__ == "__main__":
    main()

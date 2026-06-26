from __future__ import annotations

import argparse
from pathlib import Path

from standard_assistant.agent import StandardAssistantAgent
from standard_assistant.config import load_config, resolve_path
from standard_assistant.llm import build_embedding_provider
from standard_assistant.rag.chunker import chunk_pages
from standard_assistant.rag.indexer import index_chunks
from standard_assistant.rag.loader import load_document_pages


def _discover_raw_documents(raw_docs_dir: Path, supported_extensions: list[str]) -> list[Path]:
    extensions = {extension.lower() for extension in supported_extensions}
    return sorted(
        path
        for path in raw_docs_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )


def _document_id_from_path(path: Path) -> str:
    return path.stem.replace(" ", "_").replace(".", "_")


def _document_title_from_path(path: Path, default_title: str) -> str:
    normalized = path.stem.lower().replace("_", "").replace("-", "").replace(".", "")
    if "23501" in normalized:
        return "3GPP TS 23.501 - System architecture for the 5G System"
    if "23502" in normalized:
        return "3GPP TS 23.502 - Procedures for the 5G System"
    return default_title


def ingest_with_config(config: dict) -> int:
    raw_docs_dir = resolve_path(config, "raw_docs_dir")
    chroma_dir = resolve_path(config, "chroma_dir")
    embedding_provider = build_embedding_provider(config)

    documents = _discover_raw_documents(
        raw_docs_dir=raw_docs_dir,
        supported_extensions=config["knowledge_base"]["supported_extensions"],
    )
    if not documents:
        supported = ", ".join(config["knowledge_base"]["supported_extensions"])
        raise FileNotFoundError(f"No raw documents found in {raw_docs_dir}. Supported: {supported}")

    total_count = 0
    for document_path in documents:
        pages = load_document_pages(document_path)
        chunks = chunk_pages(
            pages=pages,
            document_id=_document_id_from_path(document_path),
            document_title=_document_title_from_path(
                document_path,
                config["knowledge_base"]["default_document_title"],
            ),
            source_file=document_path.name,
            release=config["knowledge_base"]["release"],
            version=config["knowledge_base"]["version"],
            chunk_size_chars=int(config["chunking"]["chunk_size_chars"]),
            chunk_overlap_chars=int(config["chunking"]["chunk_overlap_chars"]),
        )
        count = index_chunks(
            chunks=chunks,
            chroma_dir=chroma_dir,
            collection_name=config["knowledge_base"]["collection_name"],
            embedding_provider=embedding_provider,
        )
        total_count += count
        print(f"Indexed {count} chunks from {document_path}")

    print(f"Indexed {total_count} chunks from {len(documents)} document(s).")
    return total_count


def ingest(config_path: str) -> None:
    config = load_config(config_path)
    ingest_with_config(config)


def ask(config_path: str, question: str, show_trace: bool = False) -> None:
    config = load_config(config_path)
    agent = StandardAssistantAgent(config)
    run = agent.run(question)
    result = run.result

    print(f"Question type: {result.question_type.value}")
    print(f"Document scope: {result.document_scope.mode}")
    if result.document_scope.source_files:
        print(f"Scope files: {', '.join(result.document_scope.source_files)}")
    print(f"Scope reason: {result.document_scope.reason}")
    print()
    print(result.answer)
    if result.warnings:
        print()
        print("Warnings:")
        for warning in result.warnings:
            print(f"- {warning}")
    if show_trace:
        print()
        print("Harness trace:")
        print(f"Run id: {run.metadata.get('run_id')}")
        print(f"Provider: {run.metadata.get('provider')}")
        print(f"Model: {run.metadata.get('model')}")
        for step in run.trace:
            print(f"- {step.name}: {step.duration_ms} ms [{step.status}]")
            print(f"  inputs: {step.inputs}")
            print(f"  outputs: {step.outputs}")
            if step.error:
                print(f"  error: {step.error}")
        if run.llm_calls:
            print("LLM calls:")
            for call in run.llm_calls:
                print(
                    "- "
                    f"{call.provider}/{call.model}: "
                    f"system={call.system_prompt_chars} chars, "
                    f"user={call.user_prompt_chars} chars, "
                    f"response={call.response_chars} chars, "
                    f"{call.duration_ms} ms"
                )
                if call.error:
                    print(f"  error: {call.error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="3GPP TS 23.501 RAG assistant")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Index supported files under data/raw")

    ask_parser = subparsers.add_parser("ask", help="Ask a TS 23.501 question")
    ask_parser.add_argument("question", help="Question text")
    ask_parser.add_argument("--trace", action="store_true", help="Print harness trace")

    args = parser.parse_args()
    if args.command == "ingest":
        ingest(args.config)
    elif args.command == "ask":
        ask(args.config, args.question, show_trace=args.trace)


if __name__ == "__main__":
    main()

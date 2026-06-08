from __future__ import annotations

from standard_assistant.config import resolve_path
from standard_assistant.llm import APIProvider, LocalOllamaProvider, build_embedding_provider
from standard_assistant.nodes.answer_node import generate_answer
from standard_assistant.nodes.classifier import classify_question
from standard_assistant.nodes.document_router import select_document_scope
from standard_assistant.nodes.retriever_node import retrieve_context
from standard_assistant.nodes.verifier import build_warnings
from standard_assistant.rag.retriever import ChromaRetriever
from standard_assistant.types import AgentResult


def build_llm_provider(config: dict):
    provider = config["runtime"]["provider"]
    if provider == "api":
        return APIProvider(
            api_key=config["secrets"]["api_key"],
            model=config["api"]["llm_model"],
            base_url=config["api"].get("base_url"),
        )
    if provider == "local":
        return LocalOllamaProvider(
            base_url=config["local"]["llm_base_url"],
            model=config["local"]["llm_model"],
        )
    raise ValueError(f"Unsupported runtime.provider: {provider}")


class StandardAssistantAgent:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.embedding_provider = build_embedding_provider(config)
        self.retriever = ChromaRetriever(
            chroma_dir=resolve_path(config, "chroma_dir"),
            collection_name=config["knowledge_base"]["collection_name"],
            embedding_provider=self.embedding_provider,
        )
        self.llm = build_llm_provider(config)

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> AgentResult:
        question_type = classify_question(question)
        document_scope = select_document_scope(
            question=question,
            source_files=self.retriever.list_source_files(),
        )
        scoped_files = (
            document_scope.source_files if document_scope.mode == "selected" else None
        )
        chunks = retrieve_context(
            question=question,
            question_type=question_type,
            retriever=self.retriever,
            top_k=int(self.config["runtime"]["top_k"]),
            source_files=scoped_files,
        )
        warnings = build_warnings(
            question_type=question_type,
            chunks=chunks,
            min_context_chars=int(self.config["runtime"]["min_context_chars"]),
            document_scope=document_scope,
        )
        if not chunks:
            answer = "当前 TS 23.501 知识库中没有足够依据回答该问题。"
        else:
            answer = generate_answer(
                question=question,
                question_type=question_type,
                chunks=chunks,
                llm=self.llm,
                prompts_dir=resolve_path(self.config, "prompts_dir"),
                history=history,
            )
        return AgentResult(
            question=question,
            question_type=question_type,
            document_scope=document_scope,
            answer=answer,
            retrieved_chunks=chunks,
            warnings=warnings,
        )

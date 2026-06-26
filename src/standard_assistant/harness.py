from __future__ import annotations

from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import uuid4

from standard_assistant.config import resolve_path
from standard_assistant.llm import APIProvider, LocalOllamaProvider, build_embedding_provider
from standard_assistant.llm.base import EmbeddingProvider, LLMProvider
from standard_assistant.nodes.answer_node import generate_answer
from standard_assistant.nodes.classifier import classify_question
from standard_assistant.nodes.document_router import select_document_scope
from standard_assistant.nodes.retriever_node import build_retrieval_query
from standard_assistant.nodes.verifier import build_warnings
from standard_assistant.rag.retriever import ChromaRetriever
from standard_assistant.types import (
    AgentResult,
    HarnessLLMCall,
    HarnessRetrieval,
    HarnessRun,
    HarnessStep,
    RetrievedChunk,
)


def build_llm_provider(config: dict) -> LLMProvider:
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


class TracedLLMProvider(LLMProvider):
    def __init__(
        self,
        provider: LLMProvider,
        calls: list[HarnessLLMCall],
        provider_name: str,
        model_name: str,
    ) -> None:
        self.provider = provider
        self.calls = calls
        self.provider_name = provider_name
        self.model_name = model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        started = perf_counter()
        try:
            response = self.provider.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        except Exception as exc:
            self.calls.append(
                HarnessLLMCall(
                    provider=self.provider_name,
                    model=self.model_name,
                    system_prompt_chars=len(system_prompt),
                    user_prompt_chars=len(user_prompt),
                    response_chars=0,
                    duration_ms=round((perf_counter() - started) * 1000, 3),
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

        self.calls.append(
            HarnessLLMCall(
                provider=self.provider_name,
                model=self.model_name,
                system_prompt_chars=len(system_prompt),
                user_prompt_chars=len(user_prompt),
                response_chars=len(response),
                duration_ms=round((perf_counter() - started) * 1000, 3),
            )
        )
        return response


class AssistantHarness:
    """Runtime harness for the Agent/LLM pipeline.

    The harness owns provider construction, retrieval orchestration, answer generation,
    and trace capture. Thin surfaces such as CLI, Streamlit, and eval runners should
    call this instead of rebuilding pipeline pieces themselves.
    """

    def __init__(
        self,
        config: dict,
        llm: LLMProvider | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        retriever: ChromaRetriever | None = None,
    ) -> None:
        self.config = config
        self.embedding_provider = embedding_provider
        if retriever is None:
            self.embedding_provider = self.embedding_provider or build_embedding_provider(config)
            retriever = ChromaRetriever(
                chroma_dir=resolve_path(config, "chroma_dir"),
                collection_name=config["knowledge_base"]["collection_name"],
                embedding_provider=self.embedding_provider,
            )
        self.retriever = retriever
        self.llm = llm or build_llm_provider(config)

    def retrieve(self, question: str) -> HarnessRetrieval:
        trace: list[HarnessStep] = []

        started = perf_counter()
        question_type = classify_question(question)
        trace.append(
            self._step(
                name="classify",
                started=started,
                inputs={"question": question},
                outputs={"question_type": question_type.value},
            )
        )

        started = perf_counter()
        source_files = self.retriever.list_source_files()
        document_scope = select_document_scope(
            question=question,
            source_files=source_files,
        )
        trace.append(
            self._step(
                name="route_documents",
                started=started,
                inputs={"question": question, "source_files": source_files},
                outputs={
                    "mode": document_scope.mode,
                    "source_files": document_scope.source_files,
                    "reason": document_scope.reason,
                },
            )
        )

        scoped_files = (
            document_scope.source_files if document_scope.mode == "selected" else None
        )
        top_k = int(self.config["runtime"]["top_k"])
        retrieval_query = build_retrieval_query(question, question_type)

        started = perf_counter()
        chunks = self.retriever.retrieve(
            query=retrieval_query,
            top_k=top_k,
            source_files=scoped_files,
        )
        trace.append(
            self._step(
                name="retrieve",
                started=started,
                inputs={
                    "query": retrieval_query,
                    "top_k": top_k,
                    "source_files": scoped_files,
                },
                outputs={"chunks": self._chunk_refs(chunks)},
            )
        )

        return HarnessRetrieval(
            question_type=question_type,
            document_scope=document_scope,
            query=retrieval_query,
            chunks=chunks,
            trace=trace,
        )

    def run(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> HarnessRun:
        run_id = uuid4().hex
        started_at = datetime.now(UTC).isoformat()
        llm_calls: list[HarnessLLMCall] = []

        retrieval = self.retrieve(question)
        question_type = retrieval.question_type
        document_scope = retrieval.document_scope
        chunks = retrieval.chunks
        trace = list(retrieval.trace)

        started = perf_counter()
        warnings = build_warnings(
            question_type=question_type,
            chunks=chunks,
            min_context_chars=int(self.config["runtime"]["min_context_chars"]),
            document_scope=document_scope,
        )
        trace.append(
            self._step(
                name="verify_context",
                started=started,
                inputs={
                    "question_type": question_type.value,
                    "min_context_chars": int(self.config["runtime"]["min_context_chars"]),
                    "chunk_count": len(chunks),
                },
                outputs={"warnings": warnings},
            )
        )

        started = perf_counter()
        if not chunks:
            answer = "当前知识库中没有足够依据回答该问题。"
        else:
            traced_llm = TracedLLMProvider(
                provider=self.llm,
                calls=llm_calls,
                provider_name=self._provider_name(),
                model_name=self._model_name(),
            )
            try:
                answer = generate_answer(
                    question=question,
                    question_type=question_type,
                    chunks=chunks,
                    llm=traced_llm,
                    prompts_dir=resolve_path(self.config, "prompts_dir"),
                    history=history,
                )
            except Exception as exc:
                trace.append(
                    self._step(
                        name="generate_answer",
                        started=started,
                        inputs={
                            "question": question,
                            "history_turns": len(history or []),
                            "chunk_count": len(chunks),
                        },
                        outputs={},
                        status="error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                raise
        trace.append(
            self._step(
                name="generate_answer",
                started=started,
                inputs={
                    "question": question,
                    "history_turns": len(history or []),
                    "chunk_count": len(chunks),
                },
                outputs={"answer_chars": len(answer)},
            )
        )

        return HarnessRun(
            result=AgentResult(
                question=question,
                question_type=question_type,
                document_scope=document_scope,
                answer=answer,
                retrieved_chunks=chunks,
                warnings=warnings,
            ),
            trace=trace,
            llm_calls=llm_calls,
            metadata={
                "run_id": run_id,
                "started_at": started_at,
                "provider": self._provider_name(),
                "model": self._model_name(),
            },
        )

    @staticmethod
    def _step(
        name: str,
        started: float,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        status: str = "ok",
        error: str | None = None,
    ) -> HarnessStep:
        return HarnessStep(
            name=name,
            inputs=inputs,
            outputs=outputs,
            duration_ms=round((perf_counter() - started) * 1000, 3),
            status=status,
            error=error,
        )

    @staticmethod
    def _chunk_refs(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.metadata
            refs.append(
                {
                    "rank": index,
                    "source_file": metadata.get("source_file"),
                    "section": metadata.get("section"),
                    "section_title": metadata.get("section_title"),
                    "page": metadata.get("page"),
                    "distance": chunk.distance,
                    "chars": len(chunk.text),
                }
            )
        return refs

    def _provider_name(self) -> str:
        return str(self.config.get("runtime", {}).get("provider", "injected"))

    def _model_name(self) -> str:
        provider = self._provider_name()
        if provider == "api":
            return str(self.config.get("api", {}).get("llm_model", "unknown"))
        if provider == "local":
            return str(self.config.get("local", {}).get("llm_model", "unknown"))
        return type(self.llm).__name__

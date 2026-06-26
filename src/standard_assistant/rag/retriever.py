from __future__ import annotations

from pathlib import Path
import re

import chromadb

from standard_assistant.llm.base import EmbeddingProvider
from standard_assistant.types import RetrievedChunk


TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*", re.IGNORECASE)
SECTION_PATTERN = re.compile(r"\b\d+(?:\.\d+){1,6}\b")


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_PATTERN.findall(text)}


def _chunk_search_text(chunk: RetrievedChunk) -> str:
    metadata = chunk.metadata
    metadata_text = " ".join(
        str(metadata.get(key, ""))
        for key in (
            "document_id",
            "document_title",
            "source_file",
            "section",
            "section_title",
        )
    )
    return f"{metadata_text}\n{chunk.text}".lower()


def _lexical_bonus(query: str, chunk: RetrievedChunk) -> float:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0

    searchable = _chunk_search_text(chunk)
    chunk_tokens = _tokenize(searchable)
    overlap = len(query_tokens & chunk_tokens)
    bonus = overlap / max(len(query_tokens), 1)

    query_sections = set(SECTION_PATTERN.findall(query))
    chunk_section = str(chunk.metadata.get("section", ""))
    if query_sections and chunk_section in query_sections:
        bonus += 1.5

    for token in ("amf", "smf", "upf", "nssf", "ausf", "pcf", "udm", "udr", "nef"):
        if token in query_tokens and token in searchable:
            bonus += 0.15
    return bonus


def _rank_chunks(query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    def rank_key(chunk: RetrievedChunk) -> tuple[float, float]:
        distance = float("inf") if chunk.distance is None else float(chunk.distance)
        return (distance - _lexical_bonus(query, chunk), distance)

    return sorted(chunks, key=rank_key)[:top_k]


class ChromaRetriever:
    def __init__(
        self,
        chroma_dir: str | Path,
        collection_name: str,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self.embedding_provider = embedding_provider
        client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = client.get_or_create_collection(name=collection_name)

    def list_source_files(self) -> list[str]:
        result = self.collection.get(include=["metadatas"])
        metadatas = result.get("metadatas", [])
        source_files = {
            metadata.get("source_file")
            for metadata in metadatas
            if metadata and metadata.get("source_file")
        }
        return sorted(source_files)

    def retrieve(
        self,
        query: str,
        top_k: int,
        source_files: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        query_embedding = self.embedding_provider.embed([query])[0]
        overfetch_k = max(top_k, top_k * 3)
        if source_files:
            return self._retrieve_from_sources(
                query=query,
                query_embedding=query_embedding,
                top_k=top_k,
                overfetch_k=overfetch_k,
                source_files=source_files,
            )

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=overfetch_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks = self._chunks_from_query_result(result)
        return _rank_chunks(query, chunks, top_k)

    def _retrieve_from_sources(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int,
        overfetch_k: int,
        source_files: list[str],
    ) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        for source_file in source_files:
            result = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=overfetch_k,
                where={"source_file": source_file},
                include=["documents", "metadatas", "distances"],
            )
            chunks.extend(self._chunks_from_query_result(result))

        return _rank_chunks(query, chunks, top_k)

    @staticmethod
    def _chunks_from_query_result(result: dict) -> list[RetrievedChunk]:
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            chunks.append(
                RetrievedChunk(text=text, metadata=metadata or {}, distance=distance)
            )
        return chunks

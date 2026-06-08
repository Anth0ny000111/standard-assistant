from __future__ import annotations

from pathlib import Path

import chromadb

from standard_assistant.llm.base import EmbeddingProvider
from standard_assistant.types import RetrievedChunk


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
        if source_files:
            return self._retrieve_from_sources(query=query, top_k=top_k, source_files=source_files)

        query_embedding = self.embedding_provider.embed([query])[0]
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            chunks.append(
                RetrievedChunk(text=text, metadata=metadata or {}, distance=distance)
            )
        return chunks

    def _retrieve_from_sources(
        self,
        query: str,
        top_k: int,
        source_files: list[str],
    ) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        for source_file in source_files:
            query_embedding = self.embedding_provider.embed([query])[0]
            result = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where={"source_file": source_file},
                include=["documents", "metadatas", "distances"],
            )
            documents = result.get("documents", [[]])[0]
            metadatas = result.get("metadatas", [[]])[0]
            distances = result.get("distances", [[]])[0]
            for text, metadata, distance in zip(documents, metadatas, distances):
                chunks.append(
                    RetrievedChunk(text=text, metadata=metadata or {}, distance=distance)
                )

        chunks.sort(key=lambda chunk: float("inf") if chunk.distance is None else chunk.distance)
        return chunks[:top_k]

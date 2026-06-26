from __future__ import annotations

from pathlib import Path

import chromadb

from standard_assistant.llm.base import EmbeddingProvider
from standard_assistant.types import DocumentChunk


def index_chunks(
    chunks: list[DocumentChunk],
    chroma_dir: str | Path,
    collection_name: str,
    embedding_provider: EmbeddingProvider,
) -> int:
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(name=collection_name)

    if not chunks:
        return 0

    source_files = {
        str(chunk.metadata.get("source_file"))
        for chunk in chunks
        if chunk.metadata.get("source_file")
    }
    for source_file in source_files:
        collection.delete(where={"source_file": source_file})

    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk.text for chunk in batch]
        embeddings = embedding_provider.embed(texts)
        collection.upsert(
            ids=[chunk.chunk_id for chunk in batch],
            documents=texts,
            metadatas=[chunk.metadata for chunk in batch],
            embeddings=embeddings,
        )
    return len(chunks)

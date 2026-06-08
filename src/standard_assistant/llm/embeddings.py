from __future__ import annotations

from openai import OpenAI

from standard_assistant.llm.base import EmbeddingProvider


class APIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, api_key: str, model: str, base_url: str | None = None) -> None:
        if not api_key:
            raise ValueError("API_KEY is required for API embeddings.")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


class LocalEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Local embedding requires sentence-transformers. "
                "Install it with: pip install sentence-transformers"
            ) from exc
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()


def build_embedding_provider(config: dict) -> EmbeddingProvider:
    provider = config["runtime"].get("embedding_provider", config["runtime"]["provider"])
    if provider == "api":
        return APIEmbeddingProvider(
            api_key=config["secrets"]["api_key"],
            model=config["api"]["embedding_model"],
            base_url=config["api"].get("base_url"),
        )
    if provider == "local":
        return LocalEmbeddingProvider(config["local"]["embedding_model"])
    raise ValueError(f"Unsupported runtime.embedding_provider: {provider}")


OpenAIEmbeddingProvider = APIEmbeddingProvider

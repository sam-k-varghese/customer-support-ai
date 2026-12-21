from collections.abc import Iterable

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings


class FastEmbedBGEEmbeddings(Embeddings):
    """LangChain adapter for Qdrant FastEmbed's local BGE base model."""

    MODEL_NAME = "BAAI/bge-base-en-v1.5"
    VECTOR_SIZE = 768

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Create one local dense vector for each document text."""
        if not texts:
            return []
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Create a local dense vector for one search query."""
        vectors: Iterable = self._model.query_embed(text)
        return next(iter(vectors)).tolist()

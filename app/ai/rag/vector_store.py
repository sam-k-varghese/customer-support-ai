from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from app.ai.embeddings.fastembed_model import FastEmbedBGEEmbeddings
from app.core.config import settings


class KnowledgeVectorStore:
    """Manage knowledge chunks in a local Qdrant collection."""

    def __init__(
        self,
        url: str = settings.qdrant_url,
        collection_name: str = settings.qdrant_collection,
        embeddings: Embeddings | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self._client = client or QdrantClient(url=url)
        self._embeddings = embeddings or FastEmbedBGEEmbeddings()
        self._vector_store: QdrantVectorStore | None = None

    def _get_vector_store(self) -> QdrantVectorStore:
        if not self._client.collection_exists(self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self._embeddings.VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )

        if self._vector_store is None:
            self._vector_store = QdrantVectorStore(
                client=self._client,
                collection_name=self.collection_name,
                embedding=self._embeddings,
                distance=models.Distance.COSINE,
            )
        return self._vector_store

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Embed and store document chunks, returning their Qdrant point IDs."""
        if not documents:
            return []
        return self._get_vector_store().add_documents(documents)

    def similarity_search(
        self,
        query: str,
        *,
        k: int = 4,
        metadata_filter: dict[str, str] | None = None,
    ) -> list[Document]:
        """Return the nearest chunks, optionally filtered by metadata values."""
        if k < 1:
            raise ValueError("k must be greater than zero.")
        return self._get_vector_store().as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": k,
                "filter": self._metadata_filter(metadata_filter),
            },
        ).invoke(query)

    def as_retriever(
        self,
        *,
        search_type: str = "similarity",
        search_kwargs: dict | None = None,
        metadata_filter: dict[str, str] | None = None,
    ) -> VectorStoreRetriever:
        """Build a similarity or MMR retriever with optional metadata filtering."""
        if search_type not in {"similarity", "mmr"}:
            raise ValueError("search_type must be 'similarity' or 'mmr'.")

        options = dict(search_kwargs or {})
        options.setdefault("k", 4)
        if search_type == "mmr":
            options.setdefault("fetch_k", 20)
        if metadata_filter:
            options["filter"] = self._metadata_filter(metadata_filter)

        return self._get_vector_store().as_retriever(
            search_type=search_type,
            search_kwargs=options,
        )

    @staticmethod
    def _metadata_filter(
        metadata_filter: dict[str, str] | None,
    ) -> models.Filter | None:
        if not metadata_filter:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key=f"metadata.{key}",
                    match=models.MatchValue(value=value),
                )
                for key, value in metadata_filter.items()
            ]
        )

    def close(self) -> None:
        """Close the underlying Qdrant client connection."""
        self._client.close()

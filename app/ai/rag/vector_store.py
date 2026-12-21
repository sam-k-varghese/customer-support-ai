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

    def as_retriever(self, *, search_kwargs: dict | None = None) -> VectorStoreRetriever:
        """Return a LangChain retriever over the knowledge collection."""
        return self._get_vector_store().as_retriever(
            search_kwargs=search_kwargs or {"k": 4}
        )

    def close(self) -> None:
        """Close the underlying Qdrant client connection."""
        self._client.close()

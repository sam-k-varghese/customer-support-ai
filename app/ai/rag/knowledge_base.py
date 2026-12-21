from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from app.ai.rag.chunking import KnowledgeDocumentChunker
from app.ai.rag.ingestion import KnowledgeDocumentLoader
from app.ai.rag.pipeline import IngestionResult, KnowledgeBaseIngestionService
from app.ai.rag.vector_store import KnowledgeVectorStore
from app.core.config import settings


class KnowledgeBase:
    """Application-level entry point for indexing and retrieving knowledge."""

    def __init__(
        self,
        directory: Path = settings.knowledge_base_dir,
        vector_store: KnowledgeVectorStore | None = None,
    ) -> None:
        self.directory = directory
        self.vector_store = vector_store or KnowledgeVectorStore()
        self._ingestion = KnowledgeBaseIngestionService(
            loader=KnowledgeDocumentLoader(directory),
            chunker=KnowledgeDocumentChunker(),
            vector_store=self.vector_store,
        )

    def ingest(self) -> IngestionResult:
        """Load, chunk, embed, and store every supported file in the folder."""
        return self._ingestion.ingest_directory()

    def search(
        self,
        query: str,
        *,
        limit: int = 4,
        file_type: str | None = None,
        use_mmr: bool = False,
    ) -> list[Document]:
        """Retrieve relevant knowledge chunks, optionally filtered by file type."""
        metadata_filter = {"file_type": file_type} if file_type else None
        retriever: VectorStoreRetriever = self.vector_store.as_retriever(
            search_type="mmr" if use_mmr else "similarity",
            search_kwargs={"k": limit},
            metadata_filter=metadata_filter,
        )
        return retriever.invoke(query)

    def close(self) -> None:
        self.vector_store.close()

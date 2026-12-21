from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from app.ai.rag.chunking import KnowledgeDocumentChunker
from app.ai.rag.ingestion import KnowledgeDocumentLoader
from app.ai.rag.vector_store import KnowledgeVectorStore


@dataclass(frozen=True)
class IngestionResult:
    """Summary of a knowledge ingestion operation."""

    documents_loaded: int
    chunks_created: int
    point_ids: list[str]


class KnowledgeBaseIngestionService:
    """Coordinate document loading, chunking, embedding, and Qdrant storage."""

    def __init__(
        self,
        loader: KnowledgeDocumentLoader,
        chunker: KnowledgeDocumentChunker,
        vector_store: KnowledgeVectorStore,
    ) -> None:
        self._loader = loader
        self._chunker = chunker
        self._vector_store = vector_store

    def ingest_file(self, file_path: Path) -> IngestionResult:
        """Ingest one supported file and index its non-empty chunks."""
        documents = self._loader.load_file(file_path)
        return self._index_documents(documents)

    def ingest_directory(self) -> IngestionResult:
        """Ingest all supported files below the loader's configured directory."""
        documents = self._loader.load_directory()
        return self._index_documents(documents)

    def _index_documents(self, documents: list[Document]) -> IngestionResult:
        chunks = self._chunker.split_recursive(documents)
        point_ids = self._vector_store.add_documents(chunks)
        return IngestionResult(
            documents_loaded=len(documents),
            chunks_created=len(chunks),
            point_ids=point_ids,
        )

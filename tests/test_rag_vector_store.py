from langchain_core.documents import Document
from qdrant_client import QdrantClient

from app.ai.embeddings.fastembed_model import FastEmbedBGEEmbeddings
from app.ai.rag.chunking import KnowledgeDocumentChunker
from app.ai.rag.ingestion import KnowledgeDocumentLoader
from app.ai.rag.pipeline import KnowledgeBaseIngestionService
from app.ai.rag.vector_store import KnowledgeVectorStore


def test_chunks_are_added_to_qdrant_and_retrievable() -> None:
    client = QdrantClient(":memory:")
    store = KnowledgeVectorStore(
        collection_name="test_support_knowledge",
        embeddings=FastEmbedBGEEmbeddings(),
        client=client,
    )
    chunks = [
        Document(
            page_content="Refund requests are accepted within thirty days.",
            metadata={"source": "refunds.md", "chunk": 0},
        ),
        Document(
            page_content="Password reset links help customers regain account access.",
            metadata={"source": "accounts.md", "chunk": 0},
        ),
    ]

    point_ids = store.add_documents(chunks)
    retrieved = store.as_retriever(search_kwargs={"k": 1}).invoke(
        "refund requests within thirty days"
    )

    assert len(point_ids) == 2
    assert retrieved
    assert retrieved[0].metadata["source"] == "refunds.md"
    assert "Refund requests" in retrieved[0].page_content
    filtered = store.similarity_search(
        "refund requests",
        k=2,
        metadata_filter={"source": "refunds.md"},
    )
    diverse = store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 1, "fetch_k": 2},
    ).invoke("customer account and refund")
    assert filtered
    assert all(document.metadata["source"] == "refunds.md" for document in filtered)
    assert diverse
    store.close()


def test_ingestion_service_loads_chunks_and_indexes_them(tmp_path) -> None:
    policy = tmp_path / "refunds.md"
    policy.write_text(
        "Refund policy\n\nCustomers can request a refund within thirty days. "
        "The receipt is required.",
        encoding="utf-8",
    )
    client = QdrantClient(":memory:")
    store = KnowledgeVectorStore(
        collection_name="test_ingestion_pipeline",
        embeddings=FastEmbedBGEEmbeddings(),
        client=client,
    )
    service = KnowledgeBaseIngestionService(
        loader=KnowledgeDocumentLoader(tmp_path),
        chunker=KnowledgeDocumentChunker(chunk_size=80, chunk_overlap=10),
        vector_store=store,
    )

    result = service.ingest_file(policy)
    retrieved = store.as_retriever(search_kwargs={"k": 1}).invoke(
        "refund policy receipt thirty days"
    )

    assert result.documents_loaded == 1
    assert result.chunks_created >= 1
    assert len(result.point_ids) == result.chunks_created
    assert retrieved[0].metadata["source"] == "refunds.md"
    store.close()


def test_qdrant_local_disk_mode_persists_indexed_chunks(tmp_path) -> None:
    qdrant_path = tmp_path / "qdrant_data"
    document = Document(
        page_content="Warranty coverage lasts for two years.",
        metadata={"source": "warranty.txt", "file_type": "txt"},
    )
    first_client = QdrantClient(path=str(qdrant_path))
    first_store = KnowledgeVectorStore(
        collection_name="persistent_test",
        embeddings=FastEmbedBGEEmbeddings(),
        client=first_client,
    )
    first_store.add_documents([document])
    first_store.close()

    reopened_store = KnowledgeVectorStore(
        collection_name="persistent_test",
        embeddings=FastEmbedBGEEmbeddings(),
        client=QdrantClient(path=str(qdrant_path)),
    )
    retrieved = reopened_store.similarity_search("warranty duration", k=1)

    assert retrieved
    assert retrieved[0].metadata["source"] == "warranty.txt"
    assert "two years" in retrieved[0].page_content
    reopened_store.close()

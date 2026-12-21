from pathlib import Path

import pytest
from pypdf import PdfWriter

from app.ai.rag.chunking import KnowledgeDocumentChunker
from app.ai.rag.ingestion import KnowledgeDocumentLoader


def _write_sample_documents(directory: Path) -> None:
    (directory / "policy.txt").write_text(
        "Refunds are available within thirty days.\n\nKeep the receipt.",
        encoding="utf-8",
    )
    (directory / "guide.md").write_text(
        "# Account help\n\nUse the reset link to change your password.",
        encoding="utf-8",
    )
    (directory / "faq.csv").write_text(
        "question,answer\nHow long are refunds?,Thirty days\n",
        encoding="utf-8",
    )

    # A blank PDF is enough to exercise PDF loading and page metadata.
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    with (directory / "blank.pdf").open("wb") as pdf_file:
        writer.write(pdf_file)


def test_loader_reads_supported_formats_and_adds_source_metadata(tmp_path: Path) -> None:
    _write_sample_documents(tmp_path)
    loader = KnowledgeDocumentLoader(tmp_path)

    documents = loader.load_directory()

    assert len(documents) == 4
    assert {document.metadata["file_type"] for document in documents} == {
        "txt",
        "md",
        "csv",
        "pdf",
    }
    assert all("source" in document.metadata for document in documents)
    assert any(document.page_content.strip() for document in documents)


def test_loader_rejects_unsupported_file_types(tmp_path: Path) -> None:
    unsupported_file = tmp_path / "notes.docx"
    unsupported_file.write_text("Not a supported knowledge format.", encoding="utf-8")
    loader = KnowledgeDocumentLoader(tmp_path)

    with pytest.raises(ValueError, match="Unsupported file type"):
        loader.load_file(unsupported_file)


def test_loader_rejects_files_outside_knowledge_base(tmp_path: Path) -> None:
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("Outside the configured directory.", encoding="utf-8")
    loader = KnowledgeDocumentLoader(knowledge_dir)

    with pytest.raises(ValueError, match="inside the configured"):
        loader.load_file(outside_file)


def test_recursive_chunking_keeps_source_metadata(tmp_path: Path) -> None:
    _write_sample_documents(tmp_path)
    documents = KnowledgeDocumentLoader(tmp_path).load_directory()
    chunker = KnowledgeDocumentChunker(chunk_size=40, chunk_overlap=8)

    chunks = chunker.split_recursive(documents)

    assert chunks
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all("source" in chunk.metadata for chunk in chunks)
    assert any("start_index" in chunk.metadata for chunk in chunks)


def test_token_chunking_keeps_source_metadata(tmp_path: Path) -> None:
    _write_sample_documents(tmp_path)
    documents = KnowledgeDocumentLoader(tmp_path).load_directory()
    chunker = KnowledgeDocumentChunker(chunk_size=40, chunk_overlap=8)

    try:
        chunks = chunker.split_tokens(documents)
    except Exception as exc:
        if "cl100k_base.tiktoken" in str(exc):
            pytest.skip("tiktoken encoding is not cached and network is unavailable")
        raise

    assert chunks
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all("source" in chunk.metadata for chunk in chunks)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_chunker_rejects_invalid_sizes(chunk_size: int, chunk_overlap: int) -> None:
    with pytest.raises(ValueError):
        KnowledgeDocumentChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

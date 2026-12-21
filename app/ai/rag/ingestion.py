from pathlib import Path

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document


class KnowledgeDocumentLoader:
    """Load supported knowledge files from a configured knowledge-base folder."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}

    def __init__(self, knowledge_base_dir: Path) -> None:
        self.knowledge_base_dir = knowledge_base_dir.resolve()

    def load_file(self, file_path: Path) -> list[Document]:
        """Load one PDF, text, Markdown, or CSV file with source metadata."""
        resolved_path = file_path.resolve()
        if not resolved_path.is_relative_to(self.knowledge_base_dir):
            raise ValueError("Knowledge files must be inside the configured knowledge-base directory.")
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Knowledge file not found: {resolved_path}")

        extension = resolved_path.suffix.lower()
        if extension not in self.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(self.SUPPORTED_EXTENSIONS))
            raise ValueError(f"Unsupported file type '{extension}'. Supported types: {supported}.")

        if extension == ".pdf":
            loader = PyPDFLoader(str(resolved_path))
        elif extension == ".csv":
            loader = CSVLoader(str(resolved_path), encoding="utf-8")
        else:
            loader = TextLoader(str(resolved_path), encoding="utf-8")

        documents = loader.load()
        for document in documents:
            document.metadata["source"] = str(resolved_path.relative_to(self.knowledge_base_dir))
            document.metadata["file_type"] = extension.lstrip(".")
        return documents

    def load_directory(self) -> list[Document]:
        """Load supported files recursively, in stable path order."""
        documents: list[Document] = []
        for path in sorted(self.knowledge_base_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                documents.extend(self.load_file(path))
        return documents

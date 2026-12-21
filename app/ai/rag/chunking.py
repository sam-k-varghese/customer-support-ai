import re

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)


class KnowledgeDocumentChunker:
    """Clean loaded knowledge documents and split them into searchable chunks."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding_name = encoding_name

    @staticmethod
    def clean_documents(documents: list[Document]) -> list[Document]:
        """Remove null bytes and normalize whitespace while keeping metadata."""
        cleaned: list[Document] = []
        for document in documents:
            text = document.page_content.replace("\x00", "")
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            text = "\n".join(line.strip() for line in text.split("\n"))
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                cleaned.append(
                    Document(page_content=text, metadata=dict(document.metadata))
                )
        return cleaned

    def split_recursive(self, documents: list[Document]) -> list[Document]:
        """Split on natural separators first, with character-based chunk sizing."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_documents(self.clean_documents(documents))

    def split_tokens(self, documents: list[Document]) -> list[Document]:
        """Split by token count for experiments requiring a token-based limit."""
        splitter = TokenTextSplitter(
            encoding_name=self.encoding_name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        return splitter.split_documents(self.clean_documents(documents))

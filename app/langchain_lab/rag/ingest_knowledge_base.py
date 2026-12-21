"""Index supported files from the configured knowledge-base directory."""

from app.ai.rag.knowledge_base import KnowledgeBase


def main() -> None:
    knowledge_base = KnowledgeBase()
    try:
        result = knowledge_base.ingest()
        print(f"Documents loaded: {result.documents_loaded}")
        print(f"Chunks created: {result.chunks_created}")
        print(f"Qdrant point IDs: {len(result.point_ids)}")
    finally:
        knowledge_base.close()


if __name__ == "__main__":
    main()

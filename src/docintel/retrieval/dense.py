"""Mode 1: Dense vector similarity retrieval via SentenceTransformers + ChromaDB."""

from __future__ import annotations

from docintel.retrieval.types import RetrievalMode, RetrievedChunk
from docintel.vectorstore.chroma_store import ChromaVectorStore
from docintel.vectorstore.embeddings import Embedder


class DenseRetriever:
    """Semantic similarity search over ChromaDB embeddings."""

    def __init__(self, embedder: Embedder, vector_store: ChromaVectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip() or top_k <= 0:
            return []
        if self.vector_store.count() == 0:
            return []

        query_vec = self.embedder.embed_query(query.strip())
        matches = self.vector_store.query(
            query_embedding=query_vec,
            top_k=top_k,
            document_ids=document_ids,
        )

        seen_ids: set[str] = set()
        results: list[RetrievedChunk] = []
        for rank, match in enumerate(matches, start=1):
            if match.chunk_id in seen_ids:
                continue
            seen_ids.add(match.chunk_id)
            meta = match.metadata
            results.append(
                RetrievedChunk(
                    chunk_id=match.chunk_id,
                    document_id=str(meta.get("document_id", "")),
                    file_name=str(meta.get("file_name", "")),
                    file_type=str(meta.get("file_type", "")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=match.text,
                    score=float(match.score),
                    retrieval_mode=RetrievalMode.DENSE.value,
                    upload_timestamp=str(meta.get("upload_timestamp", "")),
                    dense_rank=rank,
                )
            )
        return results

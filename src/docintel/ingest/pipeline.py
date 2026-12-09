"""End-to-end document ingestion manager coordinating extraction, chunking, vectorstore, and SQLite."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from docintel.ingest.chunk import ChunkRecord, chunk_pages
from docintel.ingest.extract import (
    DocumentValidationError,
    compute_document_id,
    extract_document,
    validate_upload,
)
from docintel.memory.sqlite_store import DocumentMetadata, SQLiteStore
from docintel.retrieval.bm25 import BM25Retriever
from docintel.vectorstore.chroma_store import ChromaVectorStore
from docintel.vectorstore.embeddings import Embedder

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    """Result of ingesting a single PDF or TXT document."""

    metadata: DocumentMetadata
    duplicate: bool
    chunks_indexed: int


class DocumentIngestionPipeline:
    """Coordinates validation, extraction, chunking, embedding, and persistence."""

    def __init__(
        self,
        *,
        sqlite_store: SQLiteStore,
        vector_store: ChromaVectorStore,
        embedder: Embedder,
        bm25_retriever: BM25Retriever | None = None,
        raw_dir: Path | None = None,
        default_chunk_size: int = 500,
        default_chunk_overlap: int = 50,
        max_upload_bytes: int = 25 * 1024 * 1024,
    ) -> None:
        self.sqlite_store = sqlite_store
        self.vector_store = vector_store
        self.embedder = embedder
        self.bm25_retriever = bm25_retriever
        self.raw_dir = Path(raw_dir) if raw_dir else None
        self.default_chunk_size = default_chunk_size
        self.default_chunk_overlap = default_chunk_overlap
        self.max_upload_bytes = max_upload_bytes

        # Recover vector index if ChromaDB recovered from corruption
        if self.vector_store.recovered_from_corruption:
            self.rebuild_vector_index_from_sqlite()

        self.refresh_bm25()

    def refresh_bm25(self) -> int:
        """Reload BM25 index from SQLite chunks."""
        if self.bm25_retriever is None:
            return 0
        chunks = self.sqlite_store.load_chunks()
        self.bm25_retriever.index_chunks(chunks)
        return len(chunks)

    def rebuild_vector_index_from_sqlite(self) -> int:
        """Rebuild ChromaDB embeddings from stored SQLite chunks (recovery path)."""
        chunks = self.sqlite_store.load_chunks()
        if not chunks:
            return 0
        logger.info("Rebuilding vector index for %d chunks from SQLite.", len(chunks))
        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        return self.vector_store.upsert_chunks(chunks, embeddings)

    def ingest_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        persist_raw: bool = True,
    ) -> IngestionResult:
        """Validate, extract, chunk, embed, and store an uploaded file safely."""
        safe_name = Path(filename).name
        file_type = validate_upload(safe_name, content, max_bytes=self.max_upload_bytes)
        document_id = compute_document_id(content)

        existing = self.sqlite_store.get_document(document_id)
        if existing is not None and self.vector_store.has_document(document_id):
            logger.info("Duplicate upload detected for %s (%s)", safe_name, document_id)
            return IngestionResult(metadata=existing, duplicate=True, chunks_indexed=0)

        eff_chunk_size = chunk_size or self.default_chunk_size
        eff_overlap = self.default_chunk_overlap if chunk_overlap is None else chunk_overlap

        suffix = Path(safe_name).suffix.lower()
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                temp_path = Path(tmp.name)

            pages = extract_document(temp_path, display_name=safe_name)
        finally:
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

        if not pages:
            raise DocumentValidationError(
                f"Document '{safe_name}' contains no extractable text."
            )

        timestamp = datetime.now(timezone.utc).isoformat()
        chunks: list[ChunkRecord] = chunk_pages(
            pages,
            document_id=document_id,
            file_type=file_type,
            chunk_size=eff_chunk_size,
            chunk_overlap=eff_overlap,
            upload_timestamp=timestamp,
        )
        if not chunks:
            raise DocumentValidationError(
                f"Document '{safe_name}' produced zero non-empty text chunks."
            )

        embeddings = self.embedder.embed_texts([c.text for c in chunks])

        storage_path_str: str | None = None
        if persist_raw and self.raw_dir is not None:
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            dest = self.raw_dir / f"{document_id}_{safe_name}"
            dest.write_bytes(content)
            storage_path_str = str(dest)

        metadata = DocumentMetadata(
            document_id=document_id,
            file_name=safe_name,
            file_type=file_type,
            file_size_bytes=len(content),
            page_count=len(pages),
            chunk_count=len(chunks),
            chunk_size=eff_chunk_size,
            chunk_overlap=eff_overlap,
            upload_timestamp=timestamp,
        )

        self.vector_store.upsert_chunks(chunks, embeddings)
        self.sqlite_store.upsert_document(metadata, chunks, storage_path=storage_path_str)
        self.refresh_bm25()

        logger.info(
            "Ingested %s (%s): %d pages, %d chunks",
            safe_name,
            document_id,
            len(pages),
            len(chunks),
        )
        return IngestionResult(
            metadata=metadata,
            duplicate=False,
            chunks_indexed=len(chunks),
        )

    def ingest_file(
        self,
        path: Path,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        persist_raw: bool = False,
    ) -> IngestionResult:
        """Ingest an existing local PDF or TXT file from disk."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")
        content = path.read_bytes()
        return self.ingest_bytes(
            filename=path.name,
            content=content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            persist_raw=persist_raw,
        )

    def list_documents(self) -> list[DocumentMetadata]:
        return self.sqlite_store.list_documents()

    def get_document(self, document_id: str) -> DocumentMetadata | None:
        return self.sqlite_store.get_document(document_id)

    def delete_document(self, document_id: str) -> bool:
        """Delete a document from ChromaDB, SQLite, and managed raw storage."""
        existing = self.sqlite_store.get_document(document_id)
        if existing is None:
            return False

        storage_path = self.sqlite_store.get_document_storage_path(document_id)
        self.vector_store.delete_document(document_id)
        deleted = self.sqlite_store.delete_document(document_id)

        if storage_path:
            p = Path(storage_path)
            # Only remove managed copies named <document_id>_<filename>, never user-owned files
            if p.exists() and p.name.startswith(f"{document_id}_"):
                try:
                    p.unlink()
                except OSError:
                    pass

        self.refresh_bm25()
        logger.info("Deleted document %s (%s)", existing.file_name, document_id)
        return deleted

"""Persistent ChromaDB vector store with metadata filtering and recovery."""

from __future__ import annotations

import logging
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from docintel.ingest.chunk import ChunkRecord

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorMatch:
    """One vector similarity result returned from ChromaDB."""

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]


class ChromaVectorStore:
    """Wrapper around ChromaDB PersistentClient with corruption resilience."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "docintel_chunks",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.recovered_from_corruption = False
        self._client = None
        self._collection = None
        self._init_client()

    def _create_client_and_collection(self):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return client, collection

    def _backup_corrupted_dir(self) -> None:
        if self.persist_dir.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            backup = self.persist_dir.parent / f"{self.persist_dir.name}_corrupted_{stamp}"
            try:
                shutil.move(str(self.persist_dir), str(backup))
            except OSError:
                shutil.rmtree(self.persist_dir, ignore_errors=True)
        self.recovered_from_corruption = True

    def _preflight_sqlite_check(self) -> None:
        """Detect corrupted chroma.sqlite3 before RustBindingsAPI caches a broken system."""
        db_file = self.persist_dir / "chroma.sqlite3"
        if not db_file.exists():
            return
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(db_file), timeout=5.0)
            conn.execute("PRAGMA quick_check;").fetchone()
        except sqlite3.DatabaseError as exc:
            logger.warning(
                "Corrupted Chroma SQLite detected at %s (%s). Moving aside and rebuilding.",
                self.persist_dir,
                exc,
            )
            if conn is not None:
                conn.close()
                conn = None
            self._backup_corrupted_dir()
        finally:
            if conn is not None:
                conn.close()

    def _init_client(self) -> None:
        self._preflight_sqlite_check()
        try:
            self._client, self._collection = self._create_client_and_collection()
        except Exception as exc:
            logger.warning(
                "ChromaDB initialization failed at %s (%s). Attempting recovery.",
                self.persist_dir,
                exc,
            )
            self._backup_corrupted_dir()
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient._identifier_to_system.pop(str(self.persist_dir), None)
            self._client, self._collection = self._create_client_and_collection()

    @property
    def collection(self):
        if self._collection is None:
            self._init_client()
        return self._collection

    def count(self) -> int:
        return int(self.collection.count())

    def has_document(self, document_id: str) -> bool:
        result = self.collection.get(where={"document_id": document_id}, limit=1, include=[])
        return bool(result and result.get("ids"))

    def upsert_chunks(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
        batch_size: int = 64,
    ) -> int:
        """Upsert chunk texts, embeddings, and citation metadata in batches."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        total = 0
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embeddings = [list(vec) for vec in embeddings[start : start + batch_size]]
            self.collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                embeddings=batch_embeddings,
                documents=[c.text for c in batch_chunks],
                metadatas=[c.to_chroma_metadata() for c in batch_chunks],
            )
            total += len(batch_chunks)
        return total

    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[VectorMatch]:
        """Return top-k nearest chunks by cosine similarity."""
        total_items = self.count()
        if total_items == 0 or top_k <= 0:
            return []

        where: dict[str, Any] | None = None
        if document_ids:
            if len(document_ids) == 1:
                where = {"document_id": document_ids[0]}
            else:
                where = {"document_id": {"$in": list(document_ids)}}

        n_results = min(top_k, total_items)
        try:
            raw = self.collection.query(
                query_embeddings=[list(query_embedding)],
                n_results=n_results,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error("ChromaDB query failed: %s", exc)
            return []

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        matches: list[VectorMatch] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            # Chroma cosine distance = 1 - cosine_similarity
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            matches.append(
                VectorMatch(
                    chunk_id=chunk_id,
                    text=text or "",
                    score=similarity,
                    metadata=dict(meta or {}),
                )
            )
        return matches

    def delete_document(self, document_id: str) -> None:
        """Delete all chunks belonging to a document_id."""
        if self.count() == 0:
            return
        self.collection.delete(where={"document_id": document_id})

    def reset_collection(self) -> None:
        """Delete and recreate the collection (used by evaluation sweeps)."""
        if self._client is None:
            self._init_client()
        assert self._client is not None
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

"""SQLite persistence for document metadata, chunks, and conversation memory."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from docintel.ingest.chunk import ChunkRecord


class StorageError(RuntimeError):
    """Raised when a SQLite persistence operation fails."""


@dataclass(frozen=True)
class DocumentMetadata:
    """Stored metadata for one ingested document."""

    document_id: str
    file_name: str
    file_type: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    upload_timestamp: str


@dataclass(frozen=True)
class SessionRecord:
    """One conversation session."""

    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass(frozen=True)
class MessageRecord:
    """One turn in a conversation session."""

    id: int
    session_id: str
    role: str
    content: str
    standalone_question: str | None
    citations: list[dict[str, Any]]
    retrieval_mode: str | None
    metadata: dict[str, Any]
    created_at: str


class SQLiteStore:
    """Thread-safe SQLite store for documents, chunks, sessions, and messages."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            raise StorageError(f"Database operation failed: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    chunk_overlap INTEGER NOT NULL,
                    upload_timestamp TEXT NOT NULL,
                    storage_path TEXT
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    file_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    upload_timestamp TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc
                    ON chunks(document_id, chunk_index);

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    standalone_question TEXT,
                    citations_json TEXT,
                    retrieval_mode TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, id);
                """
            )

    # ------------------------------------------------------------------
    # Documents & Chunks
    # ------------------------------------------------------------------

    def get_document(self, document_id: str) -> DocumentMetadata | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT document_id, file_name, file_type, file_size_bytes,
                       page_count, chunk_count, chunk_size, chunk_overlap, upload_timestamp
                FROM documents WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()
        if row is None:
            return None
        return DocumentMetadata(**dict(row))

    def get_document_storage_path(self, document_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT storage_path FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return row["storage_path"] if row else None

    def list_documents(self) -> list[DocumentMetadata]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT document_id, file_name, file_type, file_size_bytes,
                       page_count, chunk_count, chunk_size, chunk_overlap, upload_timestamp
                FROM documents
                ORDER BY upload_timestamp DESC, file_name ASC
                """
            ).fetchall()
        return [DocumentMetadata(**dict(row)) for row in rows]

    def upsert_document(
        self,
        metadata: DocumentMetadata,
        chunks: list[ChunkRecord],
        storage_path: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, file_name, file_type, file_size_bytes,
                    page_count, chunk_count, chunk_size, chunk_overlap,
                    upload_timestamp, storage_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    file_name = excluded.file_name,
                    file_type = excluded.file_type,
                    file_size_bytes = excluded.file_size_bytes,
                    page_count = excluded.page_count,
                    chunk_count = excluded.chunk_count,
                    chunk_size = excluded.chunk_size,
                    chunk_overlap = excluded.chunk_overlap,
                    upload_timestamp = excluded.upload_timestamp,
                    storage_path = excluded.storage_path
                """,
                (
                    metadata.document_id,
                    metadata.file_name,
                    metadata.file_type,
                    metadata.file_size_bytes,
                    metadata.page_count,
                    metadata.chunk_count,
                    metadata.chunk_size,
                    metadata.chunk_overlap,
                    metadata.upload_timestamp,
                    storage_path,
                ),
            )
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (metadata.document_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, file_name, file_type,
                    page_number, chunk_index, text, token_count, upload_timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.document_id,
                        c.file_name,
                        c.file_type,
                        c.page_number,
                        c.chunk_index,
                        c.text,
                        c.token_count,
                        c.upload_timestamp,
                    )
                    for c in chunks
                ],
            )

    def delete_document(self, document_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
            return cur.rowcount > 0

    def load_chunks(self, document_ids: list[str] | None = None) -> list[ChunkRecord]:
        with self._connect() as conn:
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                rows = conn.execute(
                    f"""
                    SELECT chunk_id, document_id, file_name, file_type,
                           page_number, chunk_index, text, token_count, upload_timestamp
                    FROM chunks
                    WHERE document_id IN ({placeholders})
                    ORDER BY document_id, chunk_index
                    """,
                    tuple(document_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT chunk_id, document_id, file_name, file_type,
                           page_number, chunk_index, text, token_count, upload_timestamp
                    FROM chunks
                    ORDER BY document_id, chunk_index
                    """
                ).fetchall()
        return [ChunkRecord(**dict(row)) for row in rows]

    # ------------------------------------------------------------------
    # Sessions & Messages
    # ------------------------------------------------------------------

    def create_session(self, session_id: str, title: str = "New Conversation") -> SessionRecord:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, title, now, now),
            )
        return SessionRecord(
            session_id=session_id,
            title=title,
            created_at=now,
            updated_at=now,
            message_count=0,
        )

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.session_id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON s.session_id = m.session_id
                WHERE s.session_id = ?
                GROUP BY s.session_id
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return SessionRecord(**dict(row))

    def list_sessions(self) -> list[SessionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON s.session_id = m.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
        return [SessionRecord(**dict(row)) for row in rows]

    def update_session_title(self, session_id: str, title: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (title, now, session_id),
            )

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            return cur.rowcount > 0

    def add_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        standalone_question: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        retrieval_mode: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MessageRecord:
        if role not in {"user", "assistant"}:
            raise ValueError(f"Invalid role '{role}'. Must be 'user' or 'assistant'.")
        now = datetime.now(timezone.utc).isoformat()
        citations_json = json.dumps(citations or [], ensure_ascii=False)
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Session not found: {session_id}")
            cur = conn.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, standalone_question,
                    citations_json, retrieval_mode, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    standalone_question,
                    citations_json,
                    retrieval_mode,
                    metadata_json,
                    now,
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            msg_id = int(cur.lastrowid)
        return MessageRecord(
            id=msg_id,
            session_id=session_id,
            role=role,
            content=content,
            standalone_question=standalone_question,
            citations=citations or [],
            retrieval_mode=retrieval_mode,
            metadata=metadata or {},
            created_at=now,
        )

    def get_history(self, session_id: str, limit: int | None = None) -> list[MessageRecord]:
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Session not found: {session_id}")
            if limit is not None and limit > 0:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT id, session_id, role, content, standalone_question,
                               citations_json, retrieval_mode, metadata_json, created_at
                        FROM messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    ) sub ORDER BY id ASC
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, session_id, role, content, standalone_question,
                           citations_json, retrieval_mode, metadata_json, created_at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id ASC
                    """,
                    (session_id,),
                ).fetchall()

        results: list[MessageRecord] = []
        for row in rows:
            results.append(
                MessageRecord(
                    id=row["id"],
                    session_id=row["session_id"],
                    role=row["role"],
                    content=row["content"],
                    standalone_question=row["standalone_question"],
                    citations=json.loads(row["citations_json"] or "[]"),
                    retrieval_mode=row["retrieval_mode"],
                    metadata=json.loads(row["metadata_json"] or "{}"),
                    created_at=row["created_at"],
                )
            )
        return results

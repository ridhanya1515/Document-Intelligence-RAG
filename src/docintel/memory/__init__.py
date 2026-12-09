"""SQLite persistence and per-session conversation memory."""

from docintel.memory.conversation import (
    ConversationManager,
    deterministic_rewrite,
    needs_rewriting,
)
from docintel.memory.sqlite_store import (
    DocumentMetadata,
    MessageRecord,
    SessionRecord,
    SQLiteStore,
    StorageError,
)

__all__ = [
    "ConversationManager",
    "DocumentMetadata",
    "MessageRecord",
    "SQLiteStore",
    "SessionRecord",
    "StorageError",
    "deterministic_rewrite",
    "needs_rewriting",
]

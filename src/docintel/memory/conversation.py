"""Conversation session management and follow-up question rewriting."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Callable

from docintel.memory.sqlite_store import MessageRecord, SQLiteStore, SessionRecord

logger = logging.getLogger(__name__)

_FOLLOWUP_MARKERS = re.compile(
    r"\b(?:it|its|they|them|their|theirs|this|that|these|those|such|same|"
    r"former|latter|thereof|thereto|above|mentioned|more details|elaborate|explain further)\b",
    re.IGNORECASE,
)

_ELLIPTICAL_PATTERNS = re.compile(
    r"^(?:what about|how about|and what|what else|what are the|what documents|what is the|"
    r"how long|how much|when is|who is|why|can you|please explain|tell me more)\b",
    re.IGNORECASE,
)


def needs_rewriting(question: str, history: list[MessageRecord]) -> bool:
    """Heuristic check for whether a question depends on prior conversation turns."""
    if not history:
        return False
    stripped = question.strip()
    if not stripped:
        return False
    if _FOLLOWUP_MARKERS.search(stripped):
        return True
    words = stripped.split()
    if len(words) <= 8 and _ELLIPTICAL_PATTERNS.search(stripped):
        return True
    return False


def _extract_topic_hint(history: list[MessageRecord]) -> str:
    """Extract a concise topic phrase from the most recent user turn."""
    user_turns = [m.standalone_question or m.content for m in history if m.role == "user"]
    if not user_turns:
        return ""
    last_q = user_turns[-1].strip().rstrip("?.!")
    # Strip common question prefixes to isolate the subject phrase
    cleaned = re.sub(
        r"^(?:what\s+is|what\s+are|who\s+is|define|explain|describe|tell\s+me\s+about)\s+",
        "",
        last_q,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned or last_q


def deterministic_rewrite(question: str, history: list[MessageRecord]) -> str:
    """Rewrite a follow-up question into a standalone query without an LLM."""
    stripped = question.strip()
    if not needs_rewriting(stripped, history):
        return stripped
    topic = _extract_topic_hint(history)
    if not topic:
        return stripped
    # Avoid duplicating topic if already present
    if topic.lower() in stripped.lower():
        return stripped
    base = stripped.rstrip("?")
    return f"{base} (regarding {topic})?"


class ConversationManager:
    """High-level per-session conversation history and follow-up rewriting."""

    def __init__(self, store: SQLiteStore, max_history_turns: int = 6) -> None:
        self.store = store
        self.max_history_turns = max_history_turns

    def create_session(
        self, title: str = "New Conversation", session_id: str | None = None
    ) -> SessionRecord:
        sid = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        return self.store.create_session(session_id=sid, title=title)

    def get_session(self, session_id: str) -> SessionRecord | None:
        return self.store.get_session(session_id)

    def list_sessions(self) -> list[SessionRecord]:
        return self.store.list_sessions()

    def delete_session(self, session_id: str) -> bool:
        return self.store.delete_session(session_id)

    def get_history(self, session_id: str, limit: int | None = None) -> list[MessageRecord]:
        return self.store.get_history(session_id, limit=limit)

    def get_recent_history(self, session_id: str) -> list[MessageRecord]:
        return self.store.get_history(session_id, limit=self.max_history_turns * 2)

    def record_turn(
        self,
        *,
        session_id: str,
        user_question: str,
        standalone_question: str,
        assistant_answer: str,
        citations: list[dict[str, Any]] | None = None,
        retrieval_mode: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[MessageRecord, MessageRecord]:
        session = self.store.get_session(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")

        # Auto-title new conversations from the first user question
        if session.message_count == 0 and session.title == "New Conversation":
            short_title = user_question.strip()[:60]
            if len(user_question.strip()) > 60:
                short_title = short_title.rstrip() + "..."
            if short_title:
                self.store.update_session_title(session_id, short_title)

        user_msg = self.store.add_message(
            session_id=session_id,
            role="user",
            content=user_question,
            standalone_question=standalone_question,
        )
        assistant_msg = self.store.add_message(
            session_id=session_id,
            role="assistant",
            content=assistant_answer,
            standalone_question=standalone_question,
            citations=citations,
            retrieval_mode=retrieval_mode,
            metadata=metadata,
        )
        return user_msg, assistant_msg

    def rewrite_question(
        self,
        question: str,
        session_id: str | None = None,
        llm_rewriter: Callable[[str, list[MessageRecord]], str] | None = None,
    ) -> str:
        """Rewrite a follow-up question into a standalone query using session history."""
        stripped = question.strip()
        if not session_id:
            return stripped

        history = self.get_recent_history(session_id)
        if not needs_rewriting(stripped, history):
            return stripped

        if llm_rewriter is not None:
            try:
                rewritten = llm_rewriter(stripped, history).strip()
                if rewritten:
                    return rewritten
            except Exception as exc:
                logger.warning("LLM follow-up rewrite failed, using deterministic fallback: %s", exc)

        return deterministic_rewrite(stripped, history)

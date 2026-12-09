from pathlib import Path

from docintel.memory.conversation import ConversationManager, deterministic_rewrite
from docintel.memory.sqlite_store import SQLiteStore


def test_sqlite_session_history_and_followup_rewrite(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "mem.db")
    mgr = ConversationManager(store)

    sess = mgr.create_session(title="New Conversation")
    assert sess.message_count == 0

    mgr.record_turn(
        session_id=sess.session_id,
        user_question="What is KYC?",
        standalone_question="What is KYC?",
        assistant_answer="KYC is Know Your Customer.",
        citations=[{"file_name": "rbi.pdf", "page_number": 1}],
        retrieval_mode="hybrid_rerank",
    )

    history = mgr.get_history(sess.session_id)
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[1].role == "assistant"

    # Auto-titled from first question
    updated = mgr.get_session(sess.session_id)
    assert updated is not None
    assert updated.title == "What is KYC?"
    assert updated.message_count == 2

    # Deterministic follow-up rewrite resolves elliptical question
    rewritten = mgr.rewrite_question("What documents are required?", session_id=sess.session_id)
    assert "KYC" in rewritten

    # LLM rewriter path when provided
    rewritten_llm = mgr.rewrite_question(
        "What documents are required?",
        session_id=sess.session_id,
        llm_rewriter=lambda q, h: "What documents are required for KYC?",
    )
    assert rewritten_llm == "What documents are required for KYC?"

    # Delete session cascades to messages
    assert mgr.delete_session(sess.session_id) is True
    assert mgr.get_session(sess.session_id) is None


def test_deterministic_rewrite_leaves_standalone_questions_alone() -> None:
    store_msg = []
    assert deterministic_rewrite("What is the cash threshold limit?", store_msg) == "What is the cash threshold limit?"

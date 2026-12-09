from pathlib import Path

from fastapi.testclient import TestClient

from docintel.api.app import create_app
from docintel.config import REFUSAL_TEXT
from tests.conftest import create_text_pdf


def test_fastapi_full_lifecycle_documents_qa_and_sessions(
    fake_services, tmp_path: Path
) -> None:
    app = create_app(services=fake_services)
    client = TestClient(app)

    # 1. Health check
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["documents_count"] == 0

    # 2. Invalid extension rejected
    bad_ext = client.post(
        "/documents",
        files={"file": ("notes.md", b"# markdown", "text/markdown")},
    )
    assert bad_ext.status_code == 400

    # 3. Empty upload rejected
    empty_up = client.post(
        "/documents",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_up.status_code == 400

    # 4. Malformed PDF rejected cleanly
    bad_pdf = client.post(
        "/documents",
        files={"file": ("broken.pdf", b"%PDF-1.4 corrupted-garbage", "application/pdf")},
    )
    assert bad_pdf.status_code == 400

    # 5. Valid multi-page PDF upload
    pdf_path = create_text_pdf(
        tmp_path / "kyc_guide.pdf",
        [
            "Page one defines Know Your Customer (KYC) policy for Regulated Entities.",
            "Page two explains Officially Valid Documents including Passport and Aadhaar.",
        ],
    )
    pdf_bytes = pdf_path.read_bytes()
    up1 = client.post(
        "/documents",
        files={"file": ("kyc_guide.pdf", pdf_bytes, "application/pdf")},
    )
    assert up1.status_code == 201
    up1_data = up1.json()
    assert up1_data["duplicate"] is False
    doc_id = up1_data["document"]["document_id"]
    assert up1_data["document"]["page_count"] == 2

    # 6. Duplicate upload handled cleanly
    up_dup = client.post(
        "/documents",
        files={"file": ("kyc_guide.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_dup.status_code == 201
    assert up_dup.json()["duplicate"] is True

    # 7. Upload second TXT document (multi-document support)
    up2 = client.post(
        "/documents",
        files={"file": ("addendum.txt", b"Periodic updation is required every 2, 8, or 10 years.", "text/plain")},
    )
    assert up2.status_code == 201
    doc2_id = up2.json()["document"]["document_id"]

    docs_list = client.get("/documents").json()
    assert docs_list["total"] == 2

    # 8. Create session
    sess_res = client.post("/sessions", json={"title": "New Conversation"})
    assert sess_res.status_code == 201
    session_id = sess_res.json()["session_id"]

    # 9. Ask question & follow-up across all 4 retrieval modes
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        ask_res = client.post(
            "/ask",
            json={
                "question": "What is KYC?",
                "session_id": session_id,
                "retrieval_mode": mode,
                "top_k": 3,
            },
        )
        assert ask_res.status_code == 200
        body = ask_res.json()
        assert body["retrieval_mode"] == mode
        assert body["refused"] is False
        assert len(body["citations"]) >= 1
        assert body["token_usage"]["total_tokens"] is not None

    # Follow-up question uses history
    followup = client.post(
        "/ask",
        json={
            "question": "What documents are required?",
            "session_id": session_id,
            "retrieval_mode": "hybrid_rerank",
        },
    )
    assert followup.status_code == 200
    assert "KYC" in followup.json()["standalone_question"]

    # Unanswerable refusal check
    refusal = client.post(
        "/ask",
        json={"question": "Tell me about unknown_topic_xyz", "session_id": session_id},
    )
    assert refusal.status_code == 200
    assert refusal.json()["refused"] is True
    assert refusal.json()["answer"] == REFUSAL_TEXT
    assert refusal.json()["citations"] == []

    # 10. Session history & deletion
    hist = client.get(f"/sessions/{session_id}/history")
    assert hist.status_code == 200
    assert len(hist.json()["messages"]) == 12  # 6 turns * 2 messages

    sessions = client.get("/sessions").json()
    assert sessions["total"] == 1

    del_sess = client.delete(f"/sessions/{session_id}")
    assert del_sess.status_code == 200
    assert client.get(f"/sessions/{session_id}/history").status_code == 404

    # 11. Document deletion
    del_doc = client.delete(f"/documents/{doc_id}")
    assert del_doc.status_code == 200
    assert client.delete(f"/documents/{doc_id}").status_code == 404
    assert client.get("/documents").json()["total"] == 1
    assert client.delete(f"/documents/{doc2_id}").status_code == 200
    assert client.get("/documents").json()["total"] == 0


def test_bearer_token_protection_when_configured(fake_services) -> None:
    from dataclasses import replace

    fake_services.settings = replace(fake_services.settings, docintel_api_token="secret-token-123")
    app = create_app(services=fake_services)
    client = TestClient(app)

    # /health remains accessible
    assert client.get("/health").status_code == 200
    # /documents requires Bearer token
    assert client.get("/documents").status_code == 401
    assert (
        client.get("/documents", headers={"Authorization": "Bearer secret-token-123"}).status_code
        == 200
    )

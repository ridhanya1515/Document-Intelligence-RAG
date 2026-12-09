"""Streamlit frontend for Document Intelligence RAG."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_TOKEN = os.getenv("DOCINTEL_API_TOKEN", "").strip()

RETRIEVAL_MODE_LABELS = {
    "hybrid_rerank": "Hybrid + Cross-Encoder Rerank (Recommended)",
    "hybrid": "Hybrid (Dense + BM25 via RRF)",
    "dense": "Dense Vector Search (ChromaDB)",
    "bm25": "BM25 Keyword Search",
}


def _headers() -> dict[str, str]:
    if API_TOKEN:
        return {"Authorization": f"Bearer {API_TOKEN}"}
    return {}


def _api_request(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 90.0,
) -> tuple[bool, Any]:
    url = f"{API_BASE_URL}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(
                method,
                url,
                headers=_headers(),
                json=json_body,
                files=files,
                params=params,
            )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return False, f"HTTP {resp.status_code}: {detail}"
        return True, resp.json()
    except httpx.ConnectError:
        return False, (
            f"Cannot connect to FastAPI backend at {API_BASE_URL}. "
            "Start it with: uvicorn docintel.api.app:app --port 8000"
        )
    except httpx.TimeoutException:
        return False, "Request timed out while waiting for the backend."
    except Exception as exc:
        return False, f"Request failed: {exc}"


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    st.markdown("**Sources:**")
    for cit in citations:
        label = cit.get("label") or f"{cit.get('file_name')} — Page {cit.get('page_number')}"
        st.markdown(f"- `{label}`")


def _render_passages(chunks: list[dict[str, Any]]) -> None:
    if not chunks:
        return
    with st.expander(f"Retrieved Passages ({len(chunks)})", expanded=False):
        for idx, chunk in enumerate(chunks, start=1):
            header = (
                f"[{idx}] {chunk.get('file_name')} — Page {chunk.get('page_number')} "
                f"| Mode: `{chunk.get('retrieval_mode')}` | Score: `{chunk.get('score'):.4f}`"
            )
            st.markdown(f"**{header}**")
            ranks = []
            if chunk.get("dense_rank") is not None:
                ranks.append(f"Dense rank: #{chunk['dense_rank']}")
            if chunk.get("bm25_rank") is not None:
                ranks.append(f"BM25 rank: #{chunk['bm25_rank']}")
            if chunk.get("rrf_score") is not None:
                ranks.append(f"RRF: {chunk['rrf_score']:.5f}")
            if chunk.get("rerank_score") is not None:
                ranks.append(f"Rerank: {chunk['rerank_score']:.4f}")
            if ranks:
                st.caption(" | ".join(ranks))
            st.text(chunk.get("text", ""))
            st.divider()


def _render_metrics(meta: dict[str, Any]) -> None:
    parts = []
    if meta.get("retrieval_latency_ms") is not None:
        parts.append(f"Retrieval: {meta['retrieval_latency_ms']} ms")
    if meta.get("generation_latency_ms") is not None:
        parts.append(f"Generation: {meta['generation_latency_ms']} ms")
    if meta.get("total_latency_ms") is not None:
        parts.append(f"Total: {meta['total_latency_ms']} ms")
    usage = meta.get("token_usage") or {}
    if usage.get("total_tokens") is not None:
        parts.append(
            f"Tokens: {usage['total_tokens']} "
            f"(in: {usage.get('prompt_tokens')}, out: {usage.get('output_tokens')})"
        )
    if parts:
        st.caption(" | ".join(parts))


def main() -> None:
    st.set_page_config(
        page_title="Document Intelligence RAG",
        page_icon="📄",
        layout="wide",
    )

    if "session_id" not in st.session_state:
        st.session_state.session_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_retrieved_by_turn" not in st.session_state:
        st.session_state.last_retrieved_by_turn = {}

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.title("Document Intelligence RAG")
        st.caption("Grounded Regulatory & Document Q&A")

        ok_health, health_data = _api_request("GET", "/health", timeout=5.0)
        if ok_health:
            gemini_status = "Ready" if health_data.get("gemini_configured") else "Key Missing"
            st.success(
                f"Backend Online | Docs: {health_data.get('documents_count', 0)} "
                f"| Chunks: {health_data.get('chunks_count', 0)} | Gemini: {gemini_status}"
            )
        else:
            st.error(health_data)

        st.subheader("Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF or TXT file",
            type=["pdf", "txt"],
            accept_multiple_files=False,
        )
        chunk_size = st.selectbox("Chunk Size (tokens)", options=[500, 300, 800], index=0)
        if uploaded_file is not None:
            if st.button("Process & Index Document", use_container_width=True):
                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    ok, res = _api_request(
                        "POST",
                        "/documents",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                        params={"chunk_size": chunk_size},
                        timeout=180.0,
                    )
                if ok:
                    st.success(res.get("message", "Document indexed."))
                    st.rerun()
                else:
                    st.error(res)

        st.subheader("Indexed Documents")
        ok_docs, docs_data = _api_request("GET", "/documents", timeout=10.0)
        docs_list = docs_data.get("documents", []) if ok_docs else []
        if not docs_list:
            st.info("No documents indexed yet.")
        else:
            for doc in docs_list:
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(f"**{doc['file_name']}**")
                    st.caption(
                        f"{doc['page_count']} pages · {doc['chunk_count']} chunks "
                        f"({doc['chunk_size']} tok)"
                    )
                with col2:
                    if st.button("🗑️", key=f"del_doc_{doc['document_id']}", help="Delete document"):
                        ok_del, del_res = _api_request(
                            "DELETE", f"/documents/{doc['document_id']}"
                        )
                        if ok_del:
                            st.rerun()
                        else:
                            st.error(del_res)

        st.divider()
        st.subheader("Retrieval Settings")
        retrieval_mode = st.selectbox(
            "Retrieval Mode",
            options=list(RETRIEVAL_MODE_LABELS.keys()),
            format_func=lambda k: RETRIEVAL_MODE_LABELS[k],
            index=0,
        )
        top_k = st.slider("Top-K Passages", min_value=1, max_value=10, value=5)

        st.divider()
        st.subheader("Conversations")
        if st.button("➕ New Conversation", use_container_width=True):
            ok_sess, sess_data = _api_request("POST", "/sessions", json_body={"title": "New Conversation"})
            if ok_sess:
                st.session_state.session_id = sess_data["session_id"]
                st.session_state.messages = []
                st.session_state.last_retrieved_by_turn = {}
                st.rerun()
            else:
                st.error(sess_data)

        ok_sessions, sess_list_data = _api_request("GET", "/sessions", timeout=10.0)
        sessions = sess_list_data.get("sessions", []) if ok_sessions else []
        for sess in sessions[:15]:
            s_col1, s_col2 = st.columns([4, 1])
            is_active = sess["session_id"] == st.session_state.session_id
            label = f"{'🟢 ' if is_active else ''}{sess['title']}"
            with s_col1:
                if st.button(label, key=f"open_{sess['session_id']}", use_container_width=True):
                    ok_hist, hist_data = _api_request(
                        "GET", f"/sessions/{sess['session_id']}/history"
                    )
                    if ok_hist:
                        st.session_state.session_id = sess["session_id"]
                        st.session_state.messages = hist_data.get("messages", [])
                        st.rerun()
                    else:
                        st.error(hist_data)
            with s_col2:
                if st.button("✕", key=f"del_sess_{sess['session_id']}", help="Delete session"):
                    ok_ds, _ = _api_request("DELETE", f"/sessions/{sess['session_id']}")
                    if ok_ds:
                        if st.session_state.session_id == sess["session_id"]:
                            st.session_state.session_id = None
                            st.session_state.messages = []
                        st.rerun()

    # ---------------- Main Chat Area ----------------
    st.header("Ask Your Documents")
    if not st.session_state.messages:
        st.info(
            "Welcome to **Document Intelligence RAG**. Upload a PDF or TXT document in the sidebar, "
            "choose a retrieval mode, and ask questions. Every factual answer includes verified "
            "page-level citations, or an explicit refusal if evidence is not found."
        )

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("standalone_question") and idx > 0:
                    prev_q = st.session_state.messages[idx - 1].get("content", "")
                    if msg["standalone_question"] != prev_q:
                        st.caption(f"Interpreted query: _{msg['standalone_question']}_")
                _render_citations(msg.get("citations") or [])
                _render_metrics(msg.get("metadata") or {})
                retrieved = st.session_state.last_retrieved_by_turn.get(msg.get("id"))
                if retrieved:
                    _render_passages(retrieved)

    prompt = st.chat_input("Ask a question about your indexed documents...")
    if prompt:
        # Ensure active session exists
        if st.session_state.session_id is None:
            ok_new, new_sess = _api_request(
                "POST", "/sessions", json_body={"title": "New Conversation"}
            )
            if not ok_new:
                st.error(new_sess)
                return
            st.session_state.session_id = new_sess["session_id"]

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and generating grounded answer..."):
                ok_ask, ask_data = _api_request(
                    "POST",
                    "/ask",
                    json_body={
                        "question": prompt,
                        "session_id": st.session_state.session_id,
                        "retrieval_mode": retrieval_mode,
                        "top_k": top_k,
                    },
                    timeout=120.0,
                )

            if not ok_ask:
                st.error(ask_data)
            else:
                # Refresh history from backend to stay synchronized with SQLite
                ok_hist, hist_data = _api_request(
                    "GET", f"/sessions/{st.session_state.session_id}/history"
                )
                if ok_hist:
                    st.session_state.messages = hist_data.get("messages", [])
                    if st.session_state.messages:
                        last_msg = st.session_state.messages[-1]
                        st.session_state.last_retrieved_by_turn[last_msg.get("id")] = ask_data.get(
                            "retrieved_chunks", []
                        )
                st.rerun()


if __name__ == "__main__":
    main()

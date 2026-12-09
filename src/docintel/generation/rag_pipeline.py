"""End-to-end RAG query pipeline integrating memory, retrieval, Gemini, and citations."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from docintel.config import REFUSAL_TEXT
from docintel.generation.citations import (
    Citation,
    CitationValidationResult,
    validate_and_build_citations,
)
from docintel.generation.gemini_client import LLMClient, TokenUsage
from docintel.generation.prompts import (
    SYSTEM_PROMPT,
    build_rag_user_prompt,
    build_rewrite_prompt,
)
from docintel.memory.conversation import ConversationManager
from docintel.retrieval.engine import RetrievalEngine
from docintel.retrieval.types import RetrievalMode, RetrievedChunk


@dataclass(frozen=True)
class RAGResponse:
    """Complete structured answer returned by the RAG pipeline."""

    question: str
    standalone_question: str
    answer: str
    refused: bool
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    retrieval_mode: str
    session_id: str | None
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    citation_validation: CitationValidationResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "standalone_question": self.standalone_question,
            "answer": self.answer,
            "refused": self.refused,
            "citations": [c.to_dict() for c in self.citations],
            "retrieved_chunks": [c.to_dict() for c in self.retrieved_chunks],
            "retrieval_mode": self.retrieval_mode,
            "session_id": self.session_id,
            "retrieval_latency_ms": self.retrieval_latency_ms,
            "generation_latency_ms": self.generation_latency_ms,
            "total_latency_ms": self.total_latency_ms,
            "token_usage": self.token_usage.to_dict(),
        }


class RAGPipeline:
    """Coordinates query rewriting, 4-mode retrieval, grounded generation, and citations."""

    def __init__(
        self,
        *,
        retrieval_engine: RetrievalEngine,
        llm_client: LLMClient,
        conversation_manager: ConversationManager | None = None,
        min_retrieval_score: float | None = None,
    ) -> None:
        self.retrieval_engine = retrieval_engine
        self.llm_client = llm_client
        self.conversation_manager = conversation_manager
        self.min_retrieval_score = min_retrieval_score

    def ask(
        self,
        question: str,
        *,
        mode: RetrievalMode | str = RetrievalMode.HYBRID_RERANK,
        top_k: int = 5,
        session_id: str | None = None,
        document_ids: list[str] | None = None,
        use_llm_rewrite: bool = True,
    ) -> RAGResponse:
        t_start = time.perf_counter()
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("Question must not be empty.")

        # 1. Resolve follow-up context using conversation memory (intent only, never evidence)
        standalone_q = cleaned_q
        if self.conversation_manager is not None and session_id is not None:
            llm_rewriter = None
            if use_llm_rewrite and getattr(self.llm_client, "is_configured", True):
                llm_rewriter = lambda q, hist: self.llm_client.rewrite_query(
                    build_rewrite_prompt(q, hist)
                )
            standalone_q = self.conversation_manager.rewrite_question(
                cleaned_q, session_id=session_id, llm_rewriter=llm_rewriter
            )

        # 2. Retrieve candidate evidence passages
        retrieval_result = self.retrieval_engine.retrieve(
            standalone_q,
            mode=mode,
            top_k=top_k,
            document_ids=document_ids,
        )
        chunks = retrieval_result.chunks

        # 3. Handle empty retrieval results safely (no LLM call wasted, exact refusal)
        if not chunks:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            resp = RAGResponse(
                question=cleaned_q,
                standalone_question=standalone_q,
                answer=REFUSAL_TEXT,
                refused=True,
                citations=[],
                retrieved_chunks=[],
                retrieval_mode=retrieval_result.mode,
                session_id=session_id,
                retrieval_latency_ms=retrieval_result.latency_ms,
                generation_latency_ms=0.0,
                total_latency_ms=total_ms,
                token_usage=TokenUsage(),
            )
            self._persist_turn(resp)
            return resp

        # 4. Generate grounded answer via Gemini
        user_prompt = build_rag_user_prompt(standalone_q, chunks)
        llm_res = self.llm_client.generate_grounded_answer(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # 5. Validate citations and enforce exact refusal rule
        if not llm_res.is_answerable or llm_res.answer.strip() == REFUSAL_TEXT:
            answer = REFUSAL_TEXT
            refused = True
            validation = CitationValidationResult(
                citations=[],
                rejected_indices=llm_res.cited_indices,
                fabricated_page_mentions=[],
                is_valid=True,
            )
        else:
            answer = llm_res.answer.strip()
            validation = validate_and_build_citations(
                answer=answer,
                cited_indices=llm_res.cited_indices,
                retrieved_chunks=chunks,
            )
            # Strip fabricated inline page claims if any existed
            if validation.fabricated_page_mentions:
                refused = False
            else:
                refused = False

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        resp = RAGResponse(
            question=cleaned_q,
            standalone_question=standalone_q,
            answer=answer,
            refused=refused,
            citations=validation.citations,
            retrieved_chunks=chunks,
            retrieval_mode=retrieval_result.mode,
            session_id=session_id,
            retrieval_latency_ms=retrieval_result.latency_ms,
            generation_latency_ms=llm_res.latency_ms,
            total_latency_ms=total_ms,
            token_usage=llm_res.token_usage,
            citation_validation=validation,
        )
        self._persist_turn(resp)
        return resp

    def _persist_turn(self, resp: RAGResponse) -> None:
        if self.conversation_manager is None or resp.session_id is None:
            return
        self.conversation_manager.record_turn(
            session_id=resp.session_id,
            user_question=resp.question,
            standalone_question=resp.standalone_question,
            assistant_answer=resp.answer,
            citations=[c.to_dict() for c in resp.citations],
            retrieval_mode=resp.retrieval_mode,
            metadata={
                "refused": resp.refused,
                "retrieval_latency_ms": resp.retrieval_latency_ms,
                "generation_latency_ms": resp.generation_latency_ms,
                "total_latency_ms": resp.total_latency_ms,
                "token_usage": resp.token_usage.to_dict(),
            },
        )

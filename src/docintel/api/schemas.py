"""Pydantic v2 request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalModeLiteral = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class HealthResponse(BaseModel):
    status: str
    version: str
    documents_count: int
    chunks_count: int
    gemini_configured: bool
    embedding_model: str
    cross_encoder_model: str


class DocumentInfo(BaseModel):
    document_id: str
    file_name: str
    file_type: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    upload_timestamp: str


class DocumentUploadResponse(BaseModel):
    document: DocumentInfo
    duplicate: bool
    chunks_indexed: int
    message: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total: int


class DeleteResponse(BaseModel):
    deleted: bool
    id: str
    message: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=128)
    retrieval_mode: RetrievalModeLiteral = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = None


class CitationSchema(BaseModel):
    document_id: str
    file_name: str
    page_number: int
    chunk_id: str
    passage: str
    score: float
    label: str


class RetrievedChunkSchema(BaseModel):
    chunk_id: str
    document_id: str
    file_name: str
    file_type: str
    page_number: int
    chunk_index: int
    text: str
    score: float
    retrieval_mode: str
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class TokenUsageSchema(BaseModel):
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class AskResponse(BaseModel):
    question: str
    standalone_question: str
    answer: str
    refused: bool
    citations: list[CitationSchema]
    retrieved_chunks: list[RetrievedChunkSchema]
    retrieval_mode: str
    session_id: str | None
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    token_usage: TokenUsageSchema


class SessionCreateRequest(BaseModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=120)


class SessionInfo(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class SessionListResponse(BaseModel):
    sessions: list[SessionInfo]
    total: int


class MessageSchema(BaseModel):
    id: int
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    standalone_question: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_mode: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class SessionHistoryResponse(BaseModel):
    session: SessionInfo
    messages: list[MessageSchema]

"""FastAPI backend exposing ingestion, 4-mode RAG QA, and session history."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status

from docintel import __version__
from docintel.api.schemas import (
    AskRequest,
    AskResponse,
    CitationSchema,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
    HealthResponse,
    MessageSchema,
    RetrievedChunkSchema,
    SessionCreateRequest,
    SessionHistoryResponse,
    SessionInfo,
    SessionListResponse,
    TokenUsageSchema,
)
from docintel.api.security import configure_logging, verify_api_token
from docintel.generation.gemini_client import (
    GeminiConfigurationError,
    GeminiGenerationError,
)
from docintel.ingest.extract import CorruptedDocumentError, DocumentValidationError
from docintel.memory.sqlite_store import StorageError
from docintel.runtime import AppServices, build_services

logger = logging.getLogger(__name__)


def create_app(services: AppServices | None = None) -> FastAPI:
    """Build and configure the FastAPI application (supports injected test services)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "services", None) is None:
            app.state.services = build_services()
        svc: AppServices = app.state.services
        app.state.api_token = svc.settings.docintel_api_token
        configure_logging([svc.settings.gemini_api_key, svc.settings.docintel_api_token])
        logger.info("Document Intelligence RAG API initialized (v%s)", __version__)
        yield

    app = FastAPI(
        title="Document Intelligence RAG API",
        description=(
            "Production-style RAG API with PDF/TXT ingestion, 4-mode retrieval "
            "(Dense, BM25, Hybrid RRF, Hybrid + Cross-Encoder Reranking), "
            "verified page-level citations, and SQLite conversation memory."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    if services is not None:
        app.state.services = services
        app.state.api_token = services.settings.docintel_api_token
        configure_logging([services.settings.gemini_api_key, services.settings.docintel_api_token])

    def _get_services() -> AppServices:
        svc = getattr(app.state, "services", None)
        if svc is None:
            svc = build_services()
            app.state.services = svc
            app.state.api_token = svc.settings.docintel_api_token
        return svc

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        svc = _get_services()
        docs = svc.ingestion_pipeline.list_documents()
        return HealthResponse(
            status="ok",
            version=__version__,
            documents_count=len(docs),
            chunks_count=svc.vector_store.count(),
            gemini_configured=bool(getattr(svc.llm_client, "is_configured", False)),
            embedding_model=svc.settings.embedding_model,
            cross_encoder_model=svc.settings.cross_encoder_model,
        )

    @app.post(
        "/documents",
        response_model=DocumentUploadResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Documents"],
        dependencies=[Depends(verify_api_token)],
    )
    async def upload_document(
        file: UploadFile = File(...),
        chunk_size: int | None = Query(default=None, ge=100, le=2000),
        chunk_overlap: int | None = Query(default=None, ge=0, le=500),
    ) -> DocumentUploadResponse:
        svc = _get_services()
        filename = file.filename or ""
        content = await file.read()
        if len(content) > svc.settings.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum size of {svc.settings.max_upload_size_mb} MB.",
            )
        if chunk_size is not None and chunk_overlap is not None and chunk_overlap >= chunk_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="chunk_overlap must be smaller than chunk_size.",
            )
        try:
            result = svc.ingestion_pipeline.ingest_bytes(
                filename=filename,
                content=content,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                persist_raw=True,
            )
        except (DocumentValidationError, CorruptedDocumentError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Database error while storing document.",
            ) from exc

        doc_info = DocumentInfo(**result.metadata.__dict__)
        msg = (
            "Document already indexed (duplicate detected)."
            if result.duplicate
            else f"Indexed {result.chunks_indexed} chunks across {doc_info.page_count} page(s)."
        )
        return DocumentUploadResponse(
            document=doc_info,
            duplicate=result.duplicate,
            chunks_indexed=result.chunks_indexed,
            message=msg,
        )

    @app.get(
        "/documents",
        response_model=DocumentListResponse,
        tags=["Documents"],
        dependencies=[Depends(verify_api_token)],
    )
    def list_documents() -> DocumentListResponse:
        svc = _get_services()
        docs = [DocumentInfo(**d.__dict__) for d in svc.ingestion_pipeline.list_documents()]
        return DocumentListResponse(documents=docs, total=len(docs))

    @app.delete(
        "/documents/{document_id}",
        response_model=DeleteResponse,
        tags=["Documents"],
        dependencies=[Depends(verify_api_token)],
    )
    def delete_document(document_id: str) -> DeleteResponse:
        svc = _get_services()
        deleted = svc.ingestion_pipeline.delete_document(document_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )
        return DeleteResponse(
            deleted=True,
            id=document_id,
            message=f"Document '{document_id}' deleted.",
        )

    @app.post(
        "/ask",
        response_model=AskResponse,
        tags=["QA"],
        dependencies=[Depends(verify_api_token)],
    )
    def ask_question(payload: AskRequest) -> AskResponse:
        svc = _get_services()
        if payload.session_id:
            if svc.conversation_manager.get_session(payload.session_id) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Session '{payload.session_id}' not found.",
                )

        try:
            rag_resp = svc.rag_pipeline.ask(
                payload.question,
                mode=payload.retrieval_mode,
                top_k=payload.top_k,
                session_id=payload.session_id,
                document_ids=payload.document_ids,
            )
        except GeminiConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except GeminiGenerationError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        return AskResponse(
            question=rag_resp.question,
            standalone_question=rag_resp.standalone_question,
            answer=rag_resp.answer,
            refused=rag_resp.refused,
            citations=[CitationSchema(**c.to_dict()) for c in rag_resp.citations],
            retrieved_chunks=[
                RetrievedChunkSchema(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    file_name=c.file_name,
                    file_type=c.file_type,
                    page_number=c.page_number,
                    chunk_index=c.chunk_index,
                    text=c.text,
                    score=round(float(c.score), 4),
                    retrieval_mode=c.retrieval_mode,
                    dense_rank=c.dense_rank,
                    bm25_rank=c.bm25_rank,
                    rrf_score=round(float(c.rrf_score), 6) if c.rrf_score is not None else None,
                    rerank_score=round(float(c.rerank_score), 4)
                    if c.rerank_score is not None
                    else None,
                )
                for c in rag_resp.retrieved_chunks
            ],
            retrieval_mode=rag_resp.retrieval_mode,
            session_id=rag_resp.session_id,
            retrieval_latency_ms=rag_resp.retrieval_latency_ms,
            generation_latency_ms=rag_resp.generation_latency_ms,
            total_latency_ms=rag_resp.total_latency_ms,
            token_usage=TokenUsageSchema(**rag_resp.token_usage.to_dict()),
        )

    @app.get(
        "/sessions",
        response_model=SessionListResponse,
        tags=["Sessions"],
        dependencies=[Depends(verify_api_token)],
    )
    def list_sessions() -> SessionListResponse:
        svc = _get_services()
        sessions = [SessionInfo(**s.__dict__) for s in svc.conversation_manager.list_sessions()]
        return SessionListResponse(sessions=sessions, total=len(sessions))

    @app.post(
        "/sessions",
        response_model=SessionInfo,
        status_code=status.HTTP_201_CREATED,
        tags=["Sessions"],
        dependencies=[Depends(verify_api_token)],
    )
    def create_session(payload: SessionCreateRequest | None = None) -> SessionInfo:
        svc = _get_services()
        title = payload.title if payload else "New Conversation"
        session = svc.conversation_manager.create_session(title=title)
        return SessionInfo(**session.__dict__)

    @app.get(
        "/sessions/{session_id}/history",
        response_model=SessionHistoryResponse,
        tags=["Sessions"],
        dependencies=[Depends(verify_api_token)],
    )
    def get_session_history(session_id: str) -> SessionHistoryResponse:
        svc = _get_services()
        session = svc.conversation_manager.get_session(session_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found.",
            )
        messages = svc.conversation_manager.get_history(session_id)
        return SessionHistoryResponse(
            session=SessionInfo(**session.__dict__),
            messages=[
                MessageSchema(
                    id=m.id,
                    session_id=m.session_id,
                    role=m.role,  # type: ignore[arg-type]
                    content=m.content,
                    standalone_question=m.standalone_question,
                    citations=m.citations,
                    retrieval_mode=m.retrieval_mode,
                    metadata=m.metadata,
                    created_at=m.created_at,
                )
                for m in messages
            ],
        )

    @app.delete(
        "/sessions/{session_id}",
        response_model=DeleteResponse,
        tags=["Sessions"],
        dependencies=[Depends(verify_api_token)],
    )
    def delete_session(session_id: str) -> DeleteResponse:
        svc = _get_services()
        deleted = svc.conversation_manager.delete_session(session_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found.",
            )
        return DeleteResponse(
            deleted=True,
            id=session_id,
            message=f"Session '{session_id}' deleted.",
        )

    return app


app = create_app()

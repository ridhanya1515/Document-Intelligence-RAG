"""Application service container wiring storage, retrieval, memory, and Gemini."""

from __future__ import annotations

from dataclasses import dataclass

from docintel.config import Settings, get_settings
from docintel.generation.gemini_client import GeminiClient, LLMClient
from docintel.generation.rag_pipeline import RAGPipeline
from docintel.ingest.pipeline import DocumentIngestionPipeline
from docintel.memory.conversation import ConversationManager
from docintel.memory.sqlite_store import SQLiteStore
from docintel.retrieval.bm25 import BM25Retriever
from docintel.retrieval.dense import DenseRetriever
from docintel.retrieval.engine import RetrievalEngine
from docintel.retrieval.rerank import CrossEncoderReranker, PairScorer
from docintel.vectorstore.chroma_store import ChromaVectorStore
from docintel.vectorstore.embeddings import Embedder, EmbeddingService


@dataclass
class AppServices:
    """Container holding initialized application services."""

    settings: Settings
    sqlite_store: SQLiteStore
    vector_store: ChromaVectorStore
    embedder: Embedder
    bm25_retriever: BM25Retriever
    dense_retriever: DenseRetriever
    reranker: CrossEncoderReranker
    retrieval_engine: RetrievalEngine
    ingestion_pipeline: DocumentIngestionPipeline
    conversation_manager: ConversationManager
    llm_client: LLMClient
    rag_pipeline: RAGPipeline


def build_services(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    reranker_scorer: PairScorer | None = None,
    llm_client: LLMClient | None = None,
) -> AppServices:
    """Wire all RAG application components cleanly with optional test doubles."""
    cfg = settings or get_settings()

    sqlite_store = SQLiteStore(cfg.sqlite_db_path)
    vector_store = ChromaVectorStore(
        persist_dir=cfg.chroma_dir,
        collection_name=cfg.collection_name,
    )
    active_embedder: Embedder = embedder or EmbeddingService(model_name=cfg.embedding_model)
    bm25_retriever = BM25Retriever()

    ingestion_pipeline = DocumentIngestionPipeline(
        sqlite_store=sqlite_store,
        vector_store=vector_store,
        embedder=active_embedder,
        bm25_retriever=bm25_retriever,
        raw_dir=cfg.raw_dir,
        default_chunk_size=cfg.default_chunk_size,
        default_chunk_overlap=cfg.default_chunk_overlap,
        max_upload_bytes=cfg.max_upload_bytes,
    )

    dense_retriever = DenseRetriever(
        embedder=active_embedder,
        vector_store=vector_store,
    )
    reranker = CrossEncoderReranker(
        model_name=cfg.cross_encoder_model,
        scorer=reranker_scorer,
    )
    retrieval_engine = RetrievalEngine.from_components(
        dense_retriever=dense_retriever,
        bm25_retriever=bm25_retriever,
        reranker=reranker,
        rrf_k=cfg.rrf_k,
    )

    conversation_manager = ConversationManager(sqlite_store)
    active_llm: LLMClient = llm_client or GeminiClient(
        api_key=cfg.gemini_api_key,
        model=cfg.gemini_model,
        timeout_seconds=cfg.gemini_timeout_seconds,
    )
    rag_pipeline = RAGPipeline(
        retrieval_engine=retrieval_engine,
        llm_client=active_llm,
        conversation_manager=conversation_manager,
    )

    return AppServices(
        settings=cfg,
        sqlite_store=sqlite_store,
        vector_store=vector_store,
        embedder=active_embedder,
        bm25_retriever=bm25_retriever,
        dense_retriever=dense_retriever,
        reranker=reranker,
        retrieval_engine=retrieval_engine,
        ingestion_pipeline=ingestion_pipeline,
        conversation_manager=conversation_manager,
        llm_client=active_llm,
        rag_pipeline=rag_pipeline,
    )

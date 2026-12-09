"""Lightweight CPU-friendly Sentence Transformer embedding service."""

from __future__ import annotations

import logging
from typing import Protocol, Sequence

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Protocol for embedding models (real SentenceTransformer or test doubles)."""

    model_name: str

    @property
    def dimension(self) -> int:
        ...

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


class EmbeddingService:
    """Lazy-loading SentenceTransformer embedder optimized for CPU & low RAM."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = None
        self._dimension: int | None = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s on %s", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            if hasattr(self._model, "get_embedding_dimension"):
                dim = self._model.get_embedding_dimension()
            else:
                dim = self._model.get_sentence_embedding_dimension()
            if dim is None or dim <= 0:
                raise RuntimeError(
                    f"Invalid embedding dimension {dim} for model {self.model_name}"
                )
            self._dimension = int(dim)
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load_model()
        assert self._dimension is not None
        return self._dimension

    def embed_texts(self, texts: Sequence[str], batch_size: int | None = None) -> list[list[float]]:
        """Embed a sequence of passages in memory-bounded batches."""
        if not texts:
            return []
        model = self._load_model()
        bs = batch_size or self.batch_size
        vectors = model.encode(
            list(texts),
            batch_size=bs,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        result = [vec.tolist() for vec in vectors]
        if result and len(result[0]) != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {len(result[0])}"
            )
        return result

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        vectors = self.embed_texts([query.strip()], batch_size=1)
        return vectors[0]

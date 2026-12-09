"""Paths, model defaults, and environment settings.

Values come from `.env` or environment variables with safe local defaults.
A missing Gemini API key is allowed at import time and only required for
live LLM generation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# src/docintel/config.py -> repository root is two parents up.
ROOT_DIR = Path(__file__).resolve().parents[2]

load_dotenv(ROOT_DIR / ".env")


def _resolve_path(env_name: str, default: Path) -> Path:
    raw = os.getenv(env_name)
    path = Path(raw) if raw else default
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


RAW_DIR = _resolve_path("RAW_DIR", ROOT_DIR / "data" / "raw")
PROCESSED_DIR = _resolve_path("PROCESSED_DIR", ROOT_DIR / "data" / "processed")
CHROMA_DIR = _resolve_path("CHROMA_DIR", ROOT_DIR / "data" / "chroma")
SQLITE_DB_PATH = _resolve_path("SQLITE_DB_PATH", ROOT_DIR / "data" / "docintel.db")
EVAL_DIR = _resolve_path("EVAL_DIR", ROOT_DIR / "eval" / "results")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

EMBEDDING_MODEL = (
    os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
    or "sentence-transformers/all-MiniLM-L6-v2"
)
CROSS_ENCODER_MODEL = (
    os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
    or "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

DEFAULT_CHUNK_SIZE = _int_env("DEFAULT_CHUNK_SIZE", 500)
DEFAULT_CHUNK_OVERLAP = _int_env("DEFAULT_CHUNK_OVERLAP", 50)
DEFAULT_TOP_K = _int_env("DEFAULT_TOP_K", 5)
RRF_K = _int_env("RRF_K", 60)
MAX_UPLOAD_SIZE_MB = _int_env("MAX_UPLOAD_SIZE_MB", 25)
GEMINI_TIMEOUT_SECONDS = _int_env("GEMINI_TIMEOUT_SECONDS", 45)
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").strip() or "http://localhost:8000"
DOCINTEL_API_TOKEN = os.getenv("DOCINTEL_API_TOKEN", "").strip()

REFUSAL_TEXT = "I could not find this in the documents"
SUPPORTED_CHUNK_SIZES = (300, 500, 800)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings snapshot (helpful for DI and tests)."""

    raw_dir: Path = RAW_DIR
    processed_dir: Path = PROCESSED_DIR
    chroma_dir: Path = CHROMA_DIR
    sqlite_db_path: Path = SQLITE_DB_PATH
    eval_dir: Path = EVAL_DIR
    gemini_api_key: str = GEMINI_API_KEY
    gemini_model: str = GEMINI_MODEL
    embedding_model: str = EMBEDDING_MODEL
    cross_encoder_model: str = CROSS_ENCODER_MODEL
    default_chunk_size: int = DEFAULT_CHUNK_SIZE
    default_chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    default_top_k: int = DEFAULT_TOP_K
    rrf_k: int = RRF_K
    max_upload_size_mb: int = MAX_UPLOAD_SIZE_MB
    gemini_timeout_seconds: int = GEMINI_TIMEOUT_SECONDS
    api_base_url: str = API_BASE_URL
    docintel_api_token: str = DOCINTEL_API_TOKEN
    collection_name: str = "docintel_chunks"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


def get_settings() -> Settings:
    """Return current Settings loaded from environment."""
    return Settings(
        raw_dir=_resolve_path("RAW_DIR", ROOT_DIR / "data" / "raw"),
        processed_dir=_resolve_path("PROCESSED_DIR", ROOT_DIR / "data" / "processed"),
        chroma_dir=_resolve_path("CHROMA_DIR", ROOT_DIR / "data" / "chroma"),
        sqlite_db_path=_resolve_path("SQLITE_DB_PATH", ROOT_DIR / "data" / "docintel.db"),
        eval_dir=_resolve_path("EVAL_DIR", ROOT_DIR / "eval" / "results"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip()
        or "sentence-transformers/all-MiniLM-L6-v2",
        cross_encoder_model=os.getenv(
            "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ).strip()
        or "cross-encoder/ms-marco-MiniLM-L-6-v2",
        default_chunk_size=_int_env("DEFAULT_CHUNK_SIZE", 500),
        default_chunk_overlap=_int_env("DEFAULT_CHUNK_OVERLAP", 50),
        default_top_k=_int_env("DEFAULT_TOP_K", 5),
        rrf_k=_int_env("RRF_K", 60),
        max_upload_size_mb=_int_env("MAX_UPLOAD_SIZE_MB", 25),
        gemini_timeout_seconds=_int_env("GEMINI_TIMEOUT_SECONDS", 45),
        api_base_url=os.getenv("API_BASE_URL", "http://localhost:8000").strip()
        or "http://localhost:8000",
        docintel_api_token=os.getenv("DOCINTEL_API_TOKEN", "").strip(),
    )

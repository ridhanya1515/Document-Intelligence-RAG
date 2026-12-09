"""Grounded Gemini generation, prompt safeguards, and verified citations."""

from docintel.generation.citations import (
    Citation,
    CitationValidationResult,
    validate_and_build_citations,
)
from docintel.generation.gemini_client import (
    GeminiClient,
    GeminiConfigurationError,
    GeminiGenerationError,
    LLMClient,
    LLMGenerationResult,
    TokenUsage,
    parse_structured_answer,
)
from docintel.generation.prompts import (
    SYSTEM_PROMPT,
    build_rag_user_prompt,
    build_rewrite_prompt,
    format_context_passages,
    sanitize_passage_for_prompt,
)
from docintel.generation.rag_pipeline import RAGPipeline, RAGResponse

__all__ = [
    "Citation",
    "CitationValidationResult",
    "GeminiClient",
    "GeminiConfigurationError",
    "GeminiGenerationError",
    "LLMClient",
    "LLMGenerationResult",
    "RAGPipeline",
    "RAGResponse",
    "SYSTEM_PROMPT",
    "TokenUsage",
    "build_rag_user_prompt",
    "build_rewrite_prompt",
    "format_context_passages",
    "parse_structured_answer",
    "sanitize_passage_for_prompt",
    "validate_and_build_citations",
]

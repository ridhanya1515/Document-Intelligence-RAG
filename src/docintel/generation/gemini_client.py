"""Google Gemini SDK wrapper with retries, timeouts, and token usage tracking."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from docintel.config import REFUSAL_TEXT

logger = logging.getLogger(__name__)


class GeminiConfigurationError(RuntimeError):
    """Raised when Gemini API credentials are missing or invalid."""


class GeminiGenerationError(RuntimeError):
    """Raised when Gemini API generation fails after retries."""


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by Gemini API (when available)."""

    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    def to_dict(self) -> dict[str, int | None]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True)
class LLMGenerationResult:
    """Raw structured response from Gemini generation."""

    answer: str
    is_answerable: bool
    cited_indices: list[int]
    token_usage: TokenUsage
    latency_ms: float
    raw_text: str = ""


class LLMClient(Protocol):
    """Protocol for answer-generation and rewrite clients (real or mocked)."""

    def generate_grounded_answer(
        self, *, system_prompt: str, user_prompt: str
    ) -> LLMGenerationResult:
        ...

    def rewrite_query(self, prompt: str) -> str:
        ...


def parse_structured_answer(raw_text: str) -> tuple[bool, str, list[int]]:
    """Parse JSON answer from Gemini, handling markdown code fences gracefully."""
    text = (raw_text or "").strip()
    if not text:
        return False, REFUSAL_TEXT, []

    # Strip optional ```json ... ``` wrapper
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fence_match.group(1) if fence_match else text

    # Try locating a JSON object even if extra text surrounds it
    if not candidate.startswith("{"):
        brace_match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if brace_match:
            candidate = brace_match.group(0)

    try:
        payload = json.loads(candidate)
        if isinstance(payload, dict):
            is_ans = bool(payload.get("is_answerable", True))
            answer = str(payload.get("answer", "")).strip()
            raw_indices = payload.get("cited_indices", [])
            indices: list[int] = []
            if isinstance(raw_indices, list):
                for item in raw_indices:
                    try:
                        indices.append(int(item))
                    except (TypeError, ValueError):
                        continue
            if not is_ans or not answer or REFUSAL_TEXT.lower() in answer.lower():
                return False, REFUSAL_TEXT, []
            return True, answer, indices
    except json.JSONDecodeError:
        pass

    # Fallback if plain text was returned
    if REFUSAL_TEXT.lower() in text.lower():
        return False, REFUSAL_TEXT, []
    inline_indices = [int(m) for m in re.findall(r"\[(\d+)\]", text)]
    return True, text, inline_indices


class GeminiClient:
    """Official google-genai SDK client with retry, timeout, and secret-safe logging."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        fallback_model: str = "gemini-3.5-flash-lite",
        timeout_seconds: int = 45,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        client_factory: Any | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.model = model
        self.fallback_model = fallback_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._client_factory = client_factory
        self._client = None

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _get_client(self):
        if not self._api_key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Set it in your .env file."
            )
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory(self._api_key)
            else:
                from google import genai
                from google.genai import types

                self._client = genai.Client(
                    api_key=self._api_key,
                    http_options=types.HttpOptions(timeout=self.timeout_seconds * 1000),
                )
        return self._client

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        transient_tokens = (
            "429",
            "500",
            "502",
            "503",
            "504",
            "rate limit",
            "resource_exhausted",
            "unavailable",
            "timeout",
            "timed out",
            "connection",
        )
        return any(tok in msg for tok in transient_tokens)

    @staticmethod
    def _extract_usage(response: Any) -> TokenUsage:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return TokenUsage()
        prompt_t = getattr(usage, "prompt_token_count", None)
        cand_t = getattr(usage, "candidates_token_count", None)
        total_t = getattr(usage, "total_token_count", None)
        return TokenUsage(
            prompt_tokens=int(prompt_t) if prompt_t is not None else None,
            output_tokens=int(cand_t) if cand_t is not None else None,
            total_tokens=int(total_t) if total_t is not None else None,
        )

    @staticmethod
    def _is_model_unavailable_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "404" in msg and ("not_found" in msg or "no longer available" in msg)

    def _call_with_retry(self, fn):
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return fn()
            except GeminiConfigurationError:
                raise
            except Exception as exc:
                last_exc = exc
                if (
                    self.fallback_model
                    and self.model != self.fallback_model
                    and self._is_model_unavailable_error(exc)
                ):
                    logger.warning(
                        "Gemini model %s unavailable (%s); falling back to %s.",
                        self.model,
                        type(exc).__name__,
                        self.fallback_model,
                    )
                    self.model = self.fallback_model
                    continue
                if attempt + 1 < self.max_retries and self._is_transient_error(exc):
                    delay = self.base_backoff_seconds * (2**attempt)
                    logger.warning(
                        "Transient Gemini error (attempt %d/%d): %s. Retrying in %.1fs.",
                        attempt + 1,
                        self.max_retries,
                        type(exc).__name__,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                break
        raise GeminiGenerationError(
            f"Gemini request failed: {type(last_exc).__name__ if last_exc else 'UnknownError'}"
        ) from last_exc

    def generate_grounded_answer(
        self, *, system_prompt: str, user_prompt: str
    ) -> LLMGenerationResult:
        client = self._get_client()
        from google.genai import types

        t0 = time.perf_counter()

        def _invoke():
            return client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )

        response = self._call_with_retry(_invoke)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = (getattr(response, "text", None) or "").strip()
        is_answerable, answer, cited_indices = parse_structured_answer(raw_text)
        usage = self._extract_usage(response)
        return LLMGenerationResult(
            answer=answer,
            is_answerable=is_answerable,
            cited_indices=cited_indices,
            token_usage=usage,
            latency_ms=round(elapsed_ms, 2),
            raw_text=raw_text,
        )

    def rewrite_query(self, prompt: str) -> str:
        client = self._get_client()
        from google.genai import types

        def _invoke():
            return client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=128,
                ),
            )

        response = self._call_with_retry(_invoke)
        return (getattr(response, "text", None) or "").strip()

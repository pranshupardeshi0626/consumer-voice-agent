"""Google GenAI SDK (Gemini) adapter implementing LLMProvider and EmbeddingProvider."""

from __future__ import annotations

import random
import time
from collections.abc import Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel

from cva.providers.base import (
    EmptyReplyError,
    Image,
    ProviderError,
    RateLimitError,
    TokenUsage,
)


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "resource_exhausted" in msg or "rate limit" in msg or "quota" in msg


def _is_transient_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__} {exc}".lower()
    return _is_rate_limit_error(exc) or any(
        code in msg
        for code in (
            "500",
            "502",
            "503",
            "504",
            "timeout",
            "unavailable",
            "overloaded",
            "10054",
            "forcibly closed",
            "connection reset",
            "readerror",
            "connecterror",
            "remoteprotocolerror",
            "eof",
        )
    )


def _retry_sleep(attempt: int, base_delay: float = 2.0, max_delay: float = 60.0) -> None:
    delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0.0, 1.0)
    time.sleep(delay)


class GeminiLLMProvider:
    """Structured JSON generator backed by google-genai."""

    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        max_retries: int = 5,
        min_interval_seconds: float = 0.0,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env")
        self.model = model
        self.max_retries = max_retries
        self.min_interval_seconds = min_interval_seconds
        self._last_call_at = 0.0
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=60_000),
        )

    def _pace(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_call_at
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)
        self._last_call_at = time.monotonic()

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel],
        temperature: float = 0.0,
        images: Sequence[Image] = (),
    ) -> tuple[str, TokenUsage]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=[
                        *(types.Part.from_bytes(data=d, mime_type=m) for d, m in images),
                        user_prompt,
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                        response_mime_type="application/json",
                        response_json_schema=response_schema.model_json_schema(),
                    ),
                )
                raw = response.text or ""
                if not raw.strip():
                    raise EmptyReplyError("Gemini returned an empty response body")
                usage_meta = getattr(response, "usage_metadata", None)
                usage = TokenUsage(
                    input_tokens=int(getattr(usage_meta, "prompt_token_count", 0) or 0),
                    # Thinking tokens are billed as output but reported separately
                    output_tokens=int(getattr(usage_meta, "candidates_token_count", 0) or 0)
                    + int(getattr(usage_meta, "thoughts_token_count", 0) or 0),
                )
                return raw, usage
            except Exception as exc:  # noqa: BLE001 - wrap varied SDK/transport exceptions for retry
                last_exc = exc
                if attempt >= self.max_retries or not _is_transient_error(exc):
                    break
                _retry_sleep(attempt)

        if last_exc and _is_rate_limit_error(last_exc):
            raise RateLimitError(f"Gemini rate limit exhausted: {last_exc}") from last_exc
        if isinstance(last_exc, EmptyReplyError):
            raise last_exc
        raise ProviderError(f"Gemini call failed: {last_exc}") from last_exc


class GeminiEmbeddingProvider:
    """Embedding generator backed by google-genai (default gemini-embedding-001)."""

    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimensions: int = 768,
        max_retries: int = 5,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env")
        self.model = model
        self.dimensions = dimensions
        self.max_retries = max_retries
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=60_000),
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=types.EmbedContentConfig(output_dimensionality=self.dimensions),
                )
                embeddings = response.embeddings or []
                return [list(e.values) for e in embeddings]
            except Exception as exc:  # noqa: BLE001 - wrap varied SDK/transport exceptions for retry
                last_exc = exc
                if attempt >= self.max_retries or not _is_transient_error(exc):
                    break
                _retry_sleep(attempt)

        if last_exc and _is_rate_limit_error(last_exc):
            raise RateLimitError(f"Gemini embedding rate limit exhausted: {last_exc}") from last_exc
        raise ProviderError(f"Gemini embedding failed: {last_exc}") from last_exc

"""OpenAI SDK adapter implementing LLMProvider and EmbeddingProvider."""

from __future__ import annotations

import base64
import random
import time
from collections.abc import Sequence

from openai import OpenAI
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
    return "429" in msg or "rate limit" in msg or "rate_limit" in msg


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
            "connection",
            "10054",
            "forcibly closed",
            "readerror",
            "connecterror",
            "remoteprotocolerror",
        )
    )


def _retry_sleep(attempt: int, base_delay: float = 2.0, max_delay: float = 60.0) -> None:
    delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0.0, 1.0)
    time.sleep(delay)


class OpenAILLMProvider:
    """Structured JSON generator backed by OpenAI Responses/Chat structured outputs."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        max_retries: int = 5,
        min_interval_seconds: float = 0.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set in .env")
        self.model = model
        self.max_retries = max_retries
        self.min_interval_seconds = min_interval_seconds
        self._last_call_at = 0.0
        self._client = OpenAI(api_key=api_key)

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
        content: list[dict] = [{"type": "text", "text": user_prompt}]
        for data, mime in images:
            encoded = base64.b64encode(data).decode()
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
            )
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                completion = self._client.beta.chat.completions.parse(
                    model=self.model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ],
                    response_format=response_schema,
                )
                msg = completion.choices[0].message
                raw = msg.content or ""
                if not raw.strip():
                    raise EmptyReplyError("OpenAI returned an empty response body")
                usage_obj = completion.usage
                usage = TokenUsage(
                    input_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                    output_tokens=int(getattr(usage_obj, "completion_tokens", 0) or 0),
                )
                return raw, usage
            except Exception as exc:  # noqa: BLE001 - wrap varied SDK/transport exceptions for retry
                last_exc = exc
                if attempt >= self.max_retries or not _is_transient_error(exc):
                    break
                _retry_sleep(attempt)

        if last_exc and _is_rate_limit_error(last_exc):
            raise RateLimitError(f"OpenAI rate limit exhausted: {last_exc}") from last_exc
        if isinstance(last_exc, EmptyReplyError):
            raise last_exc
        raise ProviderError(f"OpenAI call failed: {last_exc}") from last_exc


class OpenAIEmbeddingProvider:
    """Embedding generator backed by OpenAI (default text-embedding-3-small)."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimensions: int = 768,
        max_retries: int = 5,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set in .env")
        self.model = model
        self.dimensions = dimensions
        self.max_retries = max_retries
        self._client = OpenAI(api_key=api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.embeddings.create(
                    model=self.model,
                    input=texts,
                    dimensions=self.dimensions,
                )
                return [list(item.embedding) for item in response.data]
            except Exception as exc:  # noqa: BLE001 - wrap varied SDK/transport exceptions for retry
                last_exc = exc
                if attempt >= self.max_retries or not _is_transient_error(exc):
                    break
                _retry_sleep(attempt)

        if last_exc and _is_rate_limit_error(last_exc):
            raise RateLimitError(f"OpenAI embedding rate limit exhausted: {last_exc}") from last_exc
        raise ProviderError(f"OpenAI embedding failed: {last_exc}") from last_exc

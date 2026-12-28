"""Unified LLM and embedding provider interface (configured via .env)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

Image = tuple[bytes, str]  # Data and MIME type


class ProviderError(RuntimeError):
    """Raised when an LLM or embedding provider call fails after retries."""


class RateLimitError(ProviderError):
    """Raised when rate-limit retries are exhausted."""


class EmptyReplyError(ProviderError):
    """Raised when the model answers with nothing, usually because it refused the text."""


@dataclass(slots=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model: str

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel],
        temperature: float = 0.0,
        images: Sequence[Image] = (),
    ) -> tuple[str, TokenUsage]:
        """Return (raw_json_string, token_usage) conforming to response_schema."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    name: str
    model: str
    dimensions: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one float embedding vector per input string."""
        ...

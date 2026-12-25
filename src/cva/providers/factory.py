"""Factory to instantiate configured LLM and embedding providers from Settings."""

from __future__ import annotations

from cva.config import Settings
from cva.providers.base import EmbeddingProvider, LLMProvider
from cva.providers.gemini import GeminiEmbeddingProvider, GeminiLLMProvider
from cva.providers.openai_provider import OpenAIEmbeddingProvider, OpenAILLMProvider


def get_llm_provider(settings: Settings, *, min_interval_seconds: float = 0.0) -> LLMProvider:
    provider = settings.llm_provider.strip().lower()
    if provider == "gemini":
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
            min_interval_seconds=min_interval_seconds,
        )
    if provider == "openai":
        return OpenAILLMProvider(
            api_key=settings.openai_api_key,
            model=settings.llm_model,
            min_interval_seconds=min_interval_seconds,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider!r} (use 'gemini' or 'openai')")


def get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    provider = settings.embedding_provider.strip().lower()
    if provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dim,
        )
    if provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dim,
        )
    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider!r} (use 'gemini' or 'openai')"
    )

"""Records every AI call in llm_usage_logs and stops at the daily budget."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

from pydantic import BaseModel

from cva.config import Settings
from cva.db import get_conn
from cva.providers.base import EmbeddingProvider, Image, LLMProvider, ProviderError, TokenUsage
from cva.providers.factory import get_embedding_provider, get_llm_provider
from cva.tagging.estimator import EMBEDDING_PRICING_PER_1M, MODEL_PRICING_PER_1M


class BudgetExceededError(ProviderError):
    """Raised before a call when today's estimated spend has reached the budget."""


def estimate_cost_usd(model: str, usage: TokenUsage) -> float:
    """Paid-rate cost. Unknown models use the highest known rates, so the budget stays safe."""
    if model in EMBEDDING_PRICING_PER_1M:
        in_rate, out_rate = EMBEDDING_PRICING_PER_1M[model], 0.0
    elif model in MODEL_PRICING_PER_1M:
        in_rate, out_rate = MODEL_PRICING_PER_1M[model]
    else:
        in_rate = max(r[0] for r in MODEL_PRICING_PER_1M.values())
        out_rate = max(r[1] for r in MODEL_PRICING_PER_1M.values())
    return (usage.input_tokens * in_rate + usage.output_tokens * out_rate) / 1_000_000


class UsageMeter:
    """Budget check and usage log for one task. Parallel calls can overshoot by one call each."""

    def __init__(self, settings: Settings, task: str, job_id: int | None = None) -> None:
        self.settings = settings
        self.task = task
        self.job_id = job_id

    def check_budget(self) -> None:
        with get_conn(self.settings) as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(est_cost_usd), 0)::float AS spent FROM llm_usage_logs"
                " WHERE created_at >= date_trunc('day', NOW(), 'UTC')"
            ).fetchone()
        budget = self.settings.llm_daily_budget_usd
        if row["spent"] >= budget:
            raise BudgetExceededError(
                f"Daily AI budget of ${budget:.2f} reached (${row['spent']:.2f} used). "
                "It resets at 00:00 UTC, or raise LLM_DAILY_BUDGET_USD."
            )

    def record(self, provider: str, model: str, usage: TokenUsage, started: float) -> None:
        with get_conn(self.settings) as conn:
            conn.execute(
                "INSERT INTO llm_usage_logs (task_name, provider, model, input_tokens,"
                " output_tokens, latency_ms, est_cost_usd, job_id)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    self.task,
                    provider,
                    model,
                    usage.input_tokens,
                    usage.output_tokens,
                    int((time.monotonic() - started) * 1000),
                    estimate_cost_usd(model, usage),
                    self.job_id,
                ),
            )
            conn.commit()


class MeteredLLM:
    def __init__(self, inner: LLMProvider, meter: UsageMeter) -> None:
        self.inner, self.meter = inner, meter
        self.name, self.model = inner.name, inner.model

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel],
        temperature: float = 0.0,
        images: Sequence[Image] = (),
    ) -> tuple[str, TokenUsage]:
        self.meter.check_budget()
        started = time.monotonic()
        raw, usage = self.inner.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
            temperature=temperature,
            images=images,
        )
        self.meter.record(self.name, self.model, usage, started)
        return raw, usage


class MeteredEmbedding:
    def __init__(self, inner: EmbeddingProvider, meter: UsageMeter) -> None:
        self.inner, self.meter = inner, meter
        self.name, self.model, self.dimensions = inner.name, inner.model, inner.dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self.meter.check_budget()
        started = time.monotonic()
        vectors = self.inner.embed_texts(texts)
        # Embedding APIs do not all report tokens, so estimate about 4 characters per token
        usage = TokenUsage(input_tokens=sum(math.ceil(len(t) / 4) for t in texts))
        self.meter.record(self.name, self.model, usage, started)
        return vectors


def metered_llm(
    settings: Settings, task: str, *, job_id: int | None = None, min_interval_seconds: float = 0.0
) -> MeteredLLM:
    inner = get_llm_provider(settings, min_interval_seconds=min_interval_seconds)
    return MeteredLLM(inner, UsageMeter(settings, task, job_id))


def metered_embedding(
    settings: Settings, task: str, *, job_id: int | None = None
) -> MeteredEmbedding:
    return MeteredEmbedding(get_embedding_provider(settings), UsageMeter(settings, task, job_id))

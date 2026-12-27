"""Token, cost, and rate-limit runtime estimation before large LLM tagging runs."""

from __future__ import annotations

import math
from dataclasses import dataclass

# Published standard per-1M-token USD pricing (checked against official docs Dec 2026).
# Free tiers are $0.00 with stricter RPM/RPD caps.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),  # paid tier; free tier is $0 with tighter RPM/RPD
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
}

EMBEDDING_PRICING_PER_1M: dict[str, float] = {
    "gemini-embedding-001": 0.15,
    "text-embedding-3-small": 0.02,
}

DEFAULT_SYSTEM_OVERHEAD_TOKENS = 380
DEFAULT_ITEM_FRAMING_TOKENS = 35
DEFAULT_OUTPUT_TOKENS_PER_REVIEW = 65


@dataclass(frozen=True)
class CostEstimate:
    review_count: int
    batch_size: int
    num_requests: int
    est_input_tokens: int
    est_output_tokens: int
    est_paid_cost_usd: float
    model: str
    pricing_note: str
    est_minutes_at_10rpm: float


def estimate_tagging_cost(
    review_char_lengths: list[int],
    *,
    model: str,
    provider: str,
    batch_size: int = 20,
) -> CostEstimate:
    """Estimate tokens, batched request count, USD cost, and 10-RPM runtime."""
    n = len(review_char_lengths)
    if n == 0:
        return CostEstimate(
            review_count=0,
            batch_size=batch_size,
            num_requests=0,
            est_input_tokens=0,
            est_output_tokens=0,
            est_paid_cost_usd=0.0,
            model=model,
            pricing_note="no reviews to tag",
            est_minutes_at_10rpm=0.0,
        )

    num_requests = math.ceil(n / batch_size)
    review_text_tokens = sum(max(1, math.ceil(c / 4)) for c in review_char_lengths)
    est_input = (
        num_requests * DEFAULT_SYSTEM_OVERHEAD_TOKENS
        + n * DEFAULT_ITEM_FRAMING_TOKENS
        + review_text_tokens
    )
    est_output = n * DEFAULT_OUTPUT_TOKENS_PER_REVIEW

    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.30, 1.50))
    paid_cost = (est_input / 1_000_000.0) * in_rate + (est_output / 1_000_000.0) * out_rate

    if model in MODEL_PRICING_PER_1M:
        note = f"paid rate ${in_rate:.2f} in / ${out_rate:.2f} out per 1M tokens"
    else:
        note = f"fallback estimate ${in_rate:.2f} in / ${out_rate:.2f} out per 1M tokens (verify provider pricing)"

    if provider.lower() == "gemini":
        note += " (Gemini AI Studio free tier = $0.00 subject to live RPM/RPD caps)"

    return CostEstimate(
        review_count=n,
        batch_size=batch_size,
        num_requests=num_requests,
        est_input_tokens=est_input,
        est_output_tokens=est_output,
        est_paid_cost_usd=round(paid_cost, 4),
        model=model,
        pricing_note=note,
        est_minutes_at_10rpm=round(num_requests / 10.0, 2),
    )

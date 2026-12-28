"""Unit tests for Phase 2 tagging validation, quote checking, cost estimator, and provider swap."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from cva.config import Settings
from cva.providers.base import EmbeddingProvider, LLMProvider, TokenUsage
from cva.providers.factory import get_embedding_provider, get_llm_provider
from cva.tagging.estimator import estimate_tagging_cost
from cva.tagging.pipeline import make_cache_key
from cva.tagging.schemas import BatchTagResponse, ReviewTagItem
from cva.tagging.validator import validate_batch_response, validate_single_tag


def test_exact_quote_verified_when_verbatim_in_text_or_title() -> None:
    item = ReviewTagItem(
        review_id=101,
        complaint_type="packaging_damage",
        severity="high",
        exact_quote="bag arrived completely torn open",
        confidence=0.95,
    )
    out = validate_single_tag(
        item,
        review_title="Terrible shipping",
        review_text="The bag arrived completely torn open and stale.",
    )
    assert out.quote_verified is True
    assert out.exact_quote == "bag arrived completely torn open"
    assert out.rejection_reason is None

    # Title substring also allowed
    item_title = ReviewTagItem(
        review_id=102,
        complaint_type="expired_stale",
        severity="high",
        exact_quote="Already expired!",
        confidence=0.9,
    )
    out_t = validate_single_tag(
        item_title,
        review_title="Already expired!",
        review_text="Best-by date was 6 months ago.",
    )
    assert out_t.quote_verified is True
    assert out_t.exact_quote == "Already expired!"


def test_hallucinated_quote_is_rejected_and_cleared() -> None:
    item = ReviewTagItem(
        review_id=201,
        complaint_type="safety_illness",
        severity="critical",
        exact_quote="I found glass shards in my soup",
        confidence=0.88,
    )
    out = validate_single_tag(
        item,
        review_title="Awful taste",
        review_text="It was too salty and I threw it away.",
    )
    assert out.quote_verified is False
    assert out.exact_quote is None
    assert out.raw_quote == "I found glass shards in my soup"
    assert out.rejection_reason == "quote_not_found_in_review"


def test_no_complaint_normalizes_severity_and_clears_quote() -> None:
    item = ReviewTagItem(
        review_id=301,
        complaint_type="no_complaint",
        severity="low",
        exact_quote="Loved it",
        confidence=0.99,
    )
    out = validate_single_tag(item, review_title="Yum", review_text="Loved it so much.")
    assert out.complaint_type == "no_complaint"
    assert out.severity == "none"
    assert out.exact_quote is None
    assert out.quote_verified is True
    assert out.rejection_reason == "normalized_severity_from_low_to_none"


def test_schema_rejects_extra_fields_and_invalid_enum() -> None:
    with pytest.raises(ValidationError):
        ReviewTagItem(
            review_id=1,
            complaint_type="made_up_type",  # type: ignore[arg-type]
            severity="low",
        )
    with pytest.raises(ValidationError):
        BatchTagResponse.model_validate_json(
            json.dumps(
                {
                    "tags": [],
                    "injected_command": "create_ticket",
                }
            )
        )


def test_validate_batch_response_blocks_unexpected_review_ids() -> None:
    payload = json.dumps(
        {
            "tags": [
                {
                    "review_id": 10,
                    "complaint_type": "expired_stale",
                    "severity": "high",
                    "exact_quote": "expired last year",
                    "confidence": 0.9,
                },
                {
                    "review_id": 999999,
                    "complaint_type": "safety_illness",
                    "severity": "critical",
                    "exact_quote": "poisoned",
                    "confidence": 1.0,
                },
            ]
        }
    )
    expected = {
        10: ("Bad", "This box expired last year."),
        11: ("Good", "Tasted fine."),
    }
    validated, missing, unexpected = validate_batch_response(payload, expected_reviews=expected)
    assert [v.review_id for v in validated] == [10]
    assert missing == [11]
    assert unexpected == [999999]


def test_cost_estimator_computes_batches_tokens_and_cost() -> None:
    est = estimate_tagging_cost(
        [140] * 1000,
        model="gpt-4o-mini",
        provider="openai",
        batch_size=20,
    )
    assert est.review_count == 1000
    assert est.num_requests == 50
    assert est.est_input_tokens > 0
    assert est.est_output_tokens == 65_000
    assert est.est_paid_cost_usd > 0.0
    assert est.est_minutes_at_10rpm == 5.0


def test_cache_key_changes_when_model_or_prompt_changes() -> None:
    revs = [{"review_id": 1, "rating": 1.0, "title": "Bad", "text": "Broken seal."}]
    k1 = make_cache_key(provider="gemini", model="gemini-2.5-flash", prompt_version="v1.0", reviews=revs)
    k2 = make_cache_key(provider="gemini", model="gemini-2.5-flash", prompt_version="v1.1", reviews=revs)
    k3 = make_cache_key(provider="openai", model="gpt-4o-mini", prompt_version="v1.0", reviews=revs)
    assert len({k1, k2, k3}) == 3


def test_provider_factory_returns_protocol_compatible_adapters() -> None:
    s_gem = Settings(
        llm_provider="gemini",
        embedding_provider="gemini",
        gemini_api_key="dummy-test-key",
        llm_model="gemini-2.5-flash",
        embedding_model="gemini-embedding-001",
    )
    s_oai = Settings(
        llm_provider="openai",
        embedding_provider="openai",
        openai_api_key="dummy-test-key",
        llm_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
    )
    assert isinstance(get_llm_provider(s_gem), LLMProvider)
    assert isinstance(get_embedding_provider(s_gem), EmbeddingProvider)
    assert isinstance(get_llm_provider(s_oai), LLMProvider)
    assert isinstance(get_embedding_provider(s_oai), EmbeddingProvider)
    assert TokenUsage(input_tokens=10, output_tokens=5).input_tokens == 10


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        ("इसे खाने के बाद मुझे उल्टी हुई।", "मुझे उल्टी हुई"),
        ("届いた時にはカビが生えていた。", "カビ"),
        ("Le cafe\u0301 est arrivé périmé.", "Le café est arrivé"),
    ],
)
def test_quotes_are_verified_in_other_languages(text: str, quote: str) -> None:
    item = ReviewTagItem(
        review_id=1, complaint_type="expired_stale", severity="high", exact_quote=quote
    )
    assert validate_single_tag(item, review_title="", review_text=text).quote_verified

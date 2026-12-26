"""Simple deterministic keyword/regex baseline for comparing against the LLM classifier.

Why this exists: in interviews, reporting LLM precision/recall alone is weak. Comparing the
LLM against a zero-cost, transparent keyword baseline proves whether the LLM earns its cost.
"""

from __future__ import annotations

import re

from cva.tagging.schemas import ComplaintType

# Ordered highest-severity first so safety keywords take priority on mixed reviews.
_BASELINE_RULES: tuple[tuple[ComplaintType, re.Pattern[str]], ...] = (
    (
        "safety_illness",
        re.compile(
            r"\b(sick|ill|illness|vomit|nausea|stomach|allergic|allergy|mold|moldy|"
            r"glass|plastic|metal|wire|insect|bug|worm|hair|contaminat|tamper|poison|hospital)\w*",
            re.IGNORECASE,
        ),
    ),
    (
        "expired_stale",
        re.compile(
            r"\b(expir|stale|rancid|spoil|sour|rotten|rot|best by|sell by|shelf life|out of date|old batch)\w*",
            re.IGNORECASE,
        ),
    ),
    (
        "packaging_damage",
        re.compile(
            r"\b(crush|smash|leak|torn|ripped|broken|shatter|dent|open|unseal|seal|melt|punctur|spill|damag)\w*",
            re.IGNORECASE,
        ),
    ),
    (
        "wrong_missing_item",
        re.compile(
            r"\b(wrong item|wrong flavor|wrong product|missing|short|only got|only received|"
            r"incomplete|half empty|counterfeit|fake|different flavor|not what i ordered|full count)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "quality_taste",
        re.compile(
            r"\b(tast|flavor|bitter|burnt|bland|watery|salty|sweet|texture|dry|hard|soft|soggy|"
            r"smell|odor|awful|terrible|disgust|horrible|yuck|gross|inedible|formula|weak|artificial)\w*",
            re.IGNORECASE,
        ),
    ),
    (
        "other_complaint",
        re.compile(
            r"\b(price|expensive|overpriced|shipping|delivery|late|refund|return|seller|customer service|auto[- ]?renew)\w*",
            re.IGNORECASE,
        ),
    ),
)


def classify_keyword_baseline(title: str, text: str) -> ComplaintType:
    """Classify a review using ordered keyword rules (returns 'no_complaint' if no rule hits)."""
    combined = f"{title or ''}\n{text or ''}"
    for label, pattern in _BASELINE_RULES:
        if pattern.search(combined):
            return label
    return "no_complaint"

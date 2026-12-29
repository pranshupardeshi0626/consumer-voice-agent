"""Code rules for possible emergencies. The AI can raise urgency, but never lower it."""

from __future__ import annotations

import re
from typing import Any

from cva.agents.schemas import InvestigatorOutput, WriterOutput
from cva.rag.retriever import EvidenceBundle

URGENCY_ORDER = ("low", "medium", "high", "critical")
SAFETY_ACTION = "Safety check first: have a person read the cited reports and check this product and batch now."

_DANGER_WORDS = re.compile(
    r"""\b(?:
    (?:got|get|getting|felt|feel|feeling|became|been|so|very|really|violently|
       (?:made|makes|making)\s(?:me|us|him|her|them|my\s\w+)(?:\s\w+)?)\s(?:sick|ill|unwell|nauseous|nauseated)(?!\s(?:of|and\stired))
    |food[-\s]?poison\w*|vomit(?:ed|ing|s)?|threw\sup|throwing\sup|diarrh\w*|stomach\s(?:cramps?|pains?)
    |salmonella|e\.?\s?coli|botulism|listeria|emergency\sroom|hives|anaphyla\w*|allergic\sreaction
    |mou?ld(?:y|ed)?|maggots?|worms?|larvae|weevils?|(?:cock)?roach(?:es)?|(?:human|long|blonde?)\shair|contaminat\w*|tainted
    |(?:pieces?|shards?|bits?|chunks?|slivers?)\sof\s(?:glass|metal|plastic|wood|wire|rubber|bone)
    |(?:broken|shattered)\sglass|glass\s(?:\w+\s){0,2}(?:broken|shattered)
    |(?:broke|chipped|cracked)\s(?:my|a|his|her)\stooth|chock?(?:ed|ing)
    |caught\s(?:on\s)?fire|on\sfire|burst\sinto\sflames
    |tamper(?:ed|ing)|(?:broken|no|missing|open(?:ed)?)\s(?:safety\s)?seal|safety\sseal\s(?:was\s)?(?:broken|open|missing)
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)
_LINK = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


def has_danger_words(text: str) -> bool:
    return bool(_DANGER_WORDS.search(text))


def remove_links(value: Any) -> Any:
    """Remove web links from AI output, so a planted link never reaches the reviewer."""
    if isinstance(value, str):
        return _LINK.sub("[link removed]", value)
    if isinstance(value, list):
        return [remove_links(v) for v in value]
    if isinstance(value, dict):
        return {k: remove_links(v) for k, v in value.items()}
    return value


def possible_harm_ids(findings: InvestigatorOutput, bundle: EvidenceBundle) -> list[str]:
    """Reviews that may describe harm, found by the AI or by the word check."""
    flagged = set(findings.possible_harm_ids)
    return [
        r.source_id
        for r in bundle.reviews
        if r.source_id in flagged or has_danger_words(f"{r.title} {r.text}")
    ]


def apply_safety_rules(
    rec: WriterOutput, harm_ids: list[str], *, safety_alert: bool, critical_alert: bool
) -> WriterOutput:
    """Set the lowest allowed urgency and make sure a person is asked to check."""
    if not (harm_ids or safety_alert):
        return rec
    floor = "critical" if critical_alert else "high"
    update: dict[str, Any] = {
        "urgency": max(rec.urgency, floor, key=URGENCY_ORDER.index),
        "recommended_action": f"{SAFETY_ACTION} {rec.recommended_action}",
        "cited_sources": list(dict.fromkeys([*rec.cited_sources, *harm_ids])),
    }
    if rec.outcome == "insufficient_evidence":
        update |= {
            "outcome": "action_recommended",
            "headline": "Possible safety problem: a person needs to check now",
            "recommended_action": SAFETY_ACTION,
            "rationale": "One credible report of possible harm is enough for a prompt check.",
            "caveats": [*rec.caveats, "The cause is not confirmed."],
        }
    return rec.model_copy(update=update)

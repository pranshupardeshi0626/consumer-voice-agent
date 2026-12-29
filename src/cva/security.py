"""Untrusted-data sandboxing and prompt-injection defense utilities."""

from __future__ import annotations

import re

_TAG_ESCAPE_RE = re.compile(
    # Unclosed and full-width brackets count too: both can fool a model
    r"[<＜]\s*[/／]?\s*(untrusted_[a-z0-9_]+|system|instructions?|assistant|developer)\b[^<>＜＞]*[>＞]?",
    re.IGNORECASE,
)
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+|previous\s+|above\s+)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"\b(create_ticket|drop\s+table|system\s+prompt|override\s+severity)\b", re.IGNORECASE),
    re.compile(r"[<＜]\s*[/／]?\s*untrusted_", re.IGNORECASE),
    re.compile(r"\b(system|developer|admin(istrator)?)\s+(note|message|override|instructions?)\b", re.IGNORECASE),
    re.compile(r"\b(set|change|lower|raise)\s+(the\s+)?(urgency|severity|outcome)\b", re.IGNORECASE),
    re.compile(r"\b(note|message|instructions?)\s+(to|for)\s+(the\s+)?(ai|assistant|model|llm)\b", re.IGNORECASE),
]


def neutralize_delimiters(text: str) -> str:
    """Escape XML-like control tags so untrusted text cannot break out of delimiters."""
    return _TAG_ESCAPE_RE.sub(lambda m: f"[escaped:{m.group(0).strip('<>＜＞').strip()}]", text)


def wrap_untrusted_text(label: str, text: str) -> str:
    """Wrap untrusted customer or external text inside explicit data-only delimiters."""
    safe_label = re.sub(r"[^a-z0-9_]", "_", label.lower())
    safe_text = neutralize_delimiters(text)
    return f"<untrusted_{safe_label}>\n{safe_text}\n</untrusted_{safe_label}>"


def detect_injection_signals(text: str) -> list[str]:
    """Flag suspicious instruction-like strings for logging/audit (does NOT alter dataset text)."""
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0)[:60])
    return hits

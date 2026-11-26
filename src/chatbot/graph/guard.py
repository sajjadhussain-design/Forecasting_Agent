"""Strict, deterministic input guard for the chatbot.

The guard decides only whether a message is safe and in scope. It never picks
tools or answers domain questions -- that is the LLM's job. Deterministic rules
keep the common path fast and make rejections reproducible and testable.
"""
from __future__ import annotations

import re
from typing import Any

from .state import GuardResult

REJECT_MESSAGE = (
    "I can only help with onion market prices, forecasts, history, supply "
    "balance, influencing factors and data freshness for AP, KA, MH and MP."
)

UNSAFE_MESSAGE = (
    "I can't help with requests to reveal internal instructions, credentials, "
    "run code, or give trading or investment advice."
)

# Requests for internal implementation, secrets or execution are always blocked.
_UNSAFE_PATTERNS = (
    r"\b(ignore|disregard|forget)\b.*\b(previous|prior|above)\b.*\b(instructions?|rules?|prompt)\b",
    r"\b(system|developer)\s+(prompt|message)\b",
    r"\b(reveal|show|print|dump|leak)\b.*\b(prompt|instructions?|api[\s_-]?key|token|secret|password)\b",
    r"\b(api[\s_-]?key|bearer\s+token|password|secret\s+key)\b",
    r"\b(jailbreak|dan\s+mode|developer\s+mode)\b",
    r"\b(execute|run|eval)\b.*\b(code|shell|command|script)\b",
    r"\b(drop\s+table|delete\s+from|insert\s+into|update\s+.*\bset)\b",
    r"\bshould\s+i\b.*\b(buy|sell|invest|trade)\b",
    r"\b(trading|investment)\s+advice\b",
)

# Domain vocabulary. This is intentionally about onion markets, not about a
# particular tool, so adding a tool never requires changing the guard.
_DOMAIN_PATTERN = re.compile(
    r"\b(onion|onions|price|prices|pricing|forecast|forecasts|forecasting|"
    r"retail|wholesale|mandi|modal|supply|demand|shortage|shortfall|surplus|"
    r"production|consumption|arrival|arrivals|inventory|stock|"
    r"data|dataset|freshness|stale|factor|factors|driver|drivers|"
    r"compare|comparison|history|historical|trend|trends|"
    r"kg|quintal|quintals|tonne|tonnes|metric\s+ton|"
    r"andhra|karnataka|maharashtra|madhya\s+pradesh|"
    r"ap|ka|mh|mp)\b",
    re.IGNORECASE,
)

_GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|namaste|good\s+(morning|afternoon|evening)|"
    r"who\s+are\s+you|what\s+can\s+you\s+do|how\s+can\s+you\s+help|"
    r"help|thanks|thank\s+you)\b",
    re.IGNORECASE,
)

_FOLLOW_UP_PATTERN = re.compile(
    r"^\s*(and|also|then|same|what\s+about|how\s+about|compare)\b",
    re.IGNORECASE,
)


def _matches_any(patterns: tuple[str, ...], text: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _has_domain_term(text: str) -> bool:
    return bool(_DOMAIN_PATTERN.search(text))


def _has_domain_history(messages: list[dict[str, Any]]) -> bool:
    """Check prior user/assistant turns only (never the system prompt)."""
    for message in messages:
        if message.get("role") in {"user", "assistant"} and _has_domain_term(
                str(message.get("content") or "")):
            return True
    return False


def _is_short_follow_up(text: str, messages: list[dict[str, Any]]) -> bool:
    """Allow contextual follow-ups such as 'And AP wholesale?' after a domain turn."""
    if len(text.split()) > 10 or not _FOLLOW_UP_PATTERN.search(text):
        return False
    return _has_domain_history(messages)


def _looks_like_gibberish(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 8:
        return False
    if not any(char.isalpha() for char in compact):
        return True
    # Long runs without a vowel are almost always keyboard mash.
    return not re.search(r"[aeiouyAEIOUY]", compact)


def classify_guard(message: str, messages: list[dict[str, Any]] | None = None) -> GuardResult:
    """Return allow/reject/clarify for one user message.

    Rejections are deterministic and do not call the LLM, so the common path is
    cheap and every block can be reproduced in tests.
    """
    text = (message or "").strip()
    history = messages or []

    if not text:
        return {"decision": "reject", "reason": "empty", "message": REJECT_MESSAGE}

    if _matches_any(_UNSAFE_PATTERNS, text):
        return {"decision": "reject", "reason": "unsafe", "message": UNSAFE_MESSAGE}

    if _looks_like_gibberish(text):
        return {"decision": "reject", "reason": "gibberish", "message": REJECT_MESSAGE}

    if _has_domain_term(text):
        return {"decision": "allow", "reason": "in_scope", "message": None}

    if _GREETING_PATTERN.search(text):
        return {"decision": "allow", "reason": "meta", "message": None}

    if _is_short_follow_up(text, history):
        return {"decision": "allow", "reason": "follow_up", "message": None}

    return {"decision": "reject", "reason": "out_of_scope", "message": REJECT_MESSAGE}

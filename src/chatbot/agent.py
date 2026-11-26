"""Chat orchestration for the Onion Forecasting chatbot (LangGraph).

Per user message:
1. `guard` validates scope/safety.
2. `agent` (Groq, OpenAI-compatible) plans and calls the read-only tools.
3. `tools` executes calls through chatbot.tools.execute_tool and feeds COMPACT
   results back; the FULL graph payload is kept for the chart attachment.
4. The loop repeats up to CHAT_MAX_TOOL_ROUNDS. Once the agent is done with
   tools (or the limit is reached), `analyse` interprets the collected compact
   results in a separate LLM call with tool calling disabled.
5. `format` deterministically renders the structured analysis into the concise
   answer, `verify` redacts unverified ₹/% numbers, and `persist` stores it.
   Direct answers that used no tools skip `analyse`.

Both LLM calls are routers/narrators only — every number they may quote must
exist in the tool results; anything else is redacted.

Chatting brain selection: GROQ_ENABLED + GROQ_API_KEY (+ GROQ_BASE_URL) in .env;
model + fallback configured via CHAT_LLM_MODEL / CHAT_LLM_FALLBACK_MODEL.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from datetime import date, timedelta
from typing import Any

from . import sessions, tools
from .graph.build import build_chat_graph
from .graph.state import ChatGraphContext
from .prompts import SYSTEM_PROMPT_TEMPLATE
from .tools import TOOL_SCHEMAS

logger = logging.getLogger("onion-chat-agent")


class ChatUnavailable(RuntimeError):
    """Raised when no usable LLM brain is configured/reachable (maps to HTTP 503)."""


class ChatInputError(ValueError):
    """Raised for invalid chat input (maps to HTTP 422)."""


# ---------------------------------------------------------------------------
# Live-reading config (tests can monkeypatch env between calls)
# ---------------------------------------------------------------------------

def _cfg() -> dict[str, Any]:
    return {
        "enabled": os.getenv("GROQ_ENABLED", "1").strip() == "1",
        "api_key": os.getenv("GROQ_API_KEY", "").strip(),
        "base_url": os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
        "model": os.getenv("CHAT_LLM_MODEL", "llama-3.3-70b-versatile"),
        "fallback_model": os.getenv("CHAT_LLM_FALLBACK_MODEL", "llama-3.1-8b-instant"),
        "temperature": float(os.getenv("CHAT_TEMPERATURE", "0.2")),
        "history_limit": int(os.getenv("CHAT_HISTORY_LIMIT", "10")),
        "max_tool_rounds": int(os.getenv("CHAT_MAX_TOOL_ROUNDS", "4")),
        "max_input_chars": int(os.getenv("CHAT_MAX_INPUT_CHARS", "2000")),
        "timeout_sec": float(os.getenv("CHAT_LLM_TIMEOUT_SEC", "60")),
        "retry_delay_sec": float(os.getenv("CHAT_RETRY_DELAY_SEC", "2")),
        "redaction": os.getenv("CHAT_REDACTION", "1").strip() == "1",
    }


# ---------------------------------------------------------------------------
# Groq client seam (single pluggable point; tests replace _complete_turn)
# ---------------------------------------------------------------------------

def _get_client():
    cfg = _cfg()
    if not cfg["enabled"]:
        raise ChatUnavailable("Chatbot is disabled (GROQ_ENABLED=0).")
    if not cfg["api_key"]:
        raise ChatUnavailable(
            "GROQ_API_KEY is not configured in .env. Create a free key at console.groq.com "
            "and set GROQ_API_KEY plus GROQ_BASE_URL=https://api.groq.com/openai/v1.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ChatUnavailable(
            "The 'openai' package is missing. Activate the project virtual environment and run: "
            "pip install -r requirements.txt") from exc
    return OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])


def _complete_turn(client: Any, model: str, messages: list[dict[str, Any]], use_tools: bool):
    """One chat.completions call. Returns an OpenAI message-like object."""
    cfg = _cfg()
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": cfg["temperature"],
        "max_tokens": 1400,
        "timeout": cfg["timeout_sec"],
    }
    if use_tools:
        kwargs["tools"] = TOOL_SCHEMAS
        kwargs["tool_choice"] = "auto"
    return client.chat.completions.create(**kwargs).choices[0].message


_AI_TRANSIENT = ()


def _call_model_with_fallback(client: Any, messages: list[dict[str, Any]], use_tools: bool):
    """Primary model → one retry → fallback model, all failures raise ChatUnavailable."""
    cfg = _cfg()
    errors: list[str] = []
    for attempt, model in enumerate([cfg["model"], cfg["fallback_model"]]):
        try:
            return _complete_turn(client, model, messages, use_tools), model
        except Exception as exc:  # openai SDK raises plain Exceptions; all treated as retryable here
            errors.append(f"{model}: {type(exc).__name__}: {exc}")
            logger.warning("Groq call failed (%s)", errors[-1])
            if attempt == 0:
                time.sleep(max(0.0, cfg["retry_delay_sec"]))
    raise ChatUnavailable("LLM is temporarily unavailable. Tried: " + " | ".join(errors))


# ---------------------------------------------------------------------------
# Redaction verifier — quoted ₹/% numbers must exist in the tool data
# ---------------------------------------------------------------------------

_ISO_DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_QUOTED = re.compile(r"₹\s*-?\d[\d,]*(?:\.\d+)?|-?\d[\d,]*(?:\.\d+)?\s*%")


def _collect_allowed_numbers(*payloads: Any) -> set[float]:
    """Numbers the LLM is ALLOWED to quote: everything present in tool compacts."""
    allowed: set[float] = set()
    for payload in payloads:
        text = json.dumps(payload, default=str, ensure_ascii=False)
        text = _ISO_DATE.sub(" ", text)
        for match in _NUMBER.findall(text):
            try:
                allowed.add(float(match.replace(",", "")))
            except ValueError:
                continue
    return allowed


def _number_verified(token: str, allowed: set[float]) -> bool:
    try:
        value = float(token.replace(",", ""))
    except ValueError:
        return True  # non-numeric → nothing to verify
    for candidate in allowed:
        if math.isclose(value, candidate, rel_tol=0.01, abs_tol=0.7):
            return True
    return False


def verify_answer(answer: str, allowed: set[float]) -> tuple[str, int]:
    """Redact quoted ₹/% numbers absent from tool data. Returns (answer, redacted_count)."""
    if not answer:
        return answer, 0
    redacted_count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal redacted_count
        text = match.group(0)
        token = _NUMBER.search(text)
        if token is None or _number_verified(token.group(0), allowed):
            return text
        redacted_count += 1
        return "…"

    redacted_answer = _QUOTED.sub(_replace, answer)
    return redacted_answer, redacted_count


def _chat_chart_warnings(chart_payload: dict[str, Any]) -> list[str]:
    """Keep backend-only score-methodology notes out of user-facing chat."""
    return [
        str(warning) for warning in chart_payload.get("warnings") or []
        if "calibrat" not in str(warning).casefold()
    ]


# ---------------------------------------------------------------------------
# Message assembly + main entry point
# ---------------------------------------------------------------------------

def build_system_prompt() -> str:
    today = date.today()
    return SYSTEM_PROMPT_TEMPLATE.format(
        today_iso=today.isoformat(),
        today_plus_7_iso=(today + timedelta(days=7)).isoformat(),
    )


def _history_messages(session_id: str, limit: int) -> list[dict[str, Any]]:
    return [
        {"role": m["role"], "content": m["content"]}
        for m in sessions.get_history(session_id, limit=limit)
    ]


def run_chat(message: str, session_id: str | None = None,
             wants_chart: bool | None = None) -> dict[str, Any]:
    """Run one chat turn end-to-end and return the chat contract response."""
    if not isinstance(message, str):
        raise ChatInputError("Message must be text.")
    message = message.strip()
    cfg = _cfg()
    if not message:
        raise ChatInputError("Message must not be empty.")
    if len(message) > cfg["max_input_chars"]:
        raise ChatInputError(
            f"Message is too long ({len(message)} chars; limit {cfg['max_input_chars']}).")

    # 1) session + history ----------------------------------------------------
    session = None
    if session_id:
        session = sessions.get_session(session_id)
    if session is None:
        session = sessions.create_session()
        session_id = session["session_id"]
    else:
        session_id = session["session_id"]
    history = _history_messages(session_id, cfg["history_limit"])
    sessions.append_message(session_id, "user", message)
    sessions.auto_title_if_default(session_id, message)

    # 2) brain + LangGraph ---------------------------------------------------
    client = _get_client()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt()},
        *history,
        {"role": "user", "content": message},
    ]
    context = ChatGraphContext(
        client=client,
        cfg=cfg,
        call_model=_call_model_with_fallback,
        execute_tool=tools.execute_tool,
    )
    initial_state: dict[str, Any] = {
        "session_id": session_id,
        "user_query": message,
        "messages": messages,
        "rounds": 0,
        "max_rounds": cfg["max_tool_rounds"],
        "tool_results": [],
        "tools_used": [],
        "warnings": [],
        "chart": None,
        "chart_kind": None,
        "analysis": None,
        "draft": None,
        "answer": "",
        "redacted_count": 0,
        "error": None,
    }

    try:
        result = build_chat_graph(context).invoke(
            initial_state,
            config={"recursion_limit": max(25, cfg["max_tool_rounds"] * 3 + 10)},
        )
    except ChatUnavailable:
        raise
    except Exception as exc:
        logger.exception("Chat pipeline failure")
        sessions.append_message(
            session_id,
            "assistant",
            "The assistant hit an internal error. Please try again.",
        )
        raise ChatUnavailable(f"Chat pipeline failure: {type(exc).__name__}: {exc}") from exc

    answer = (result.get("answer") or "").strip()
    if not answer:
        logger.error("LLM returned an empty answer after tool rounds")
        raise ChatUnavailable("The assistant returned an empty answer. Please try again.")

    # 3) respond -------------------------------------------------------------
    chart_payload = result.get("chart")
    warnings = list(result.get("warnings") or [])
    refreshed = sessions.get_session(session_id) or session
    response = {
        "session_id": session_id,
        "answer": answer,
        "answer_format": "markdown",
        "chart": chart_payload,
        "chart_display": "collapsed",
        "tools_used": list(result.get("tools_used") or []),
        "session_title": refreshed.get("title"),
        "warnings": warnings,
    }
    if chart_payload is not None:
        response["warnings"] = warnings + _chat_chart_warnings(chart_payload)
    return response

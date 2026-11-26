"""Nodes for the chatbot LangGraph.

The graph is intentionally small:

    guard -> agent <-> tools -> analyse -> format -> verify -> persist

`agent` plans tool calls and `analyse` interprets the collected results with
tools disabled. `tools` is the only place tool code is executed. `format` and
`verify` are deterministic so they cannot invent facts.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..prompts import ANALYSIS_PROMPT
from ..sessions import append_message
from ..tools import ToolOutcome, tool_message_content
from .guard import REJECT_MESSAGE, classify_guard
from .state import ChatGraphContext, ChatState

logger = logging.getLogger("onion-chat-graph")


# ---------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------

def _tool_calls(reply: Any) -> list[Any]:
    return list(getattr(reply, "tool_calls", None) or [])


def _assistant_record(reply: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "role": "assistant",
        "content": reply.content or "",
    }
    calls = _tool_calls(reply)
    if calls:
        record["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments or "{}",
                },
            }
            for call in calls
        ]
    return record


def _last_message(state: ChatState) -> dict[str, Any]:
    messages = state.get("messages") or []
    return messages[-1] if messages else {}


def _last_assistant_content(state: ChatState) -> str:
    for message in reversed(state.get("messages") or []):
        if message.get("role") == "assistant":
            return str(message.get("content") or "")
    return ""


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------

def guard_node(state: ChatState, ctx: ChatGraphContext) -> dict[str, Any]:
    result = classify_guard(state.get("user_query", ""), state.get("messages") or [])
    return {"guard": result}


def guard_reply_node(state: ChatState, ctx: ChatGraphContext) -> dict[str, Any]:
    guard = state.get("guard") or {}
    message = guard.get("message") or REJECT_MESSAGE
    return {"draft": message, "answer": message}


# ---------------------------------------------------------------------------
# Agent + tool loop
# ---------------------------------------------------------------------------

def agent_node(state: ChatState, ctx: ChatGraphContext) -> dict[str, Any]:
    reply, _model = ctx.call_model(ctx.client, state.get("messages") or [], True)
    record = _assistant_record(reply)
    update: dict[str, Any] = {"messages": [record]}
    if not record.get("tool_calls"):
        update["draft"] = record["content"]
    return update


def tools_node(state: ChatState, ctx: ChatGraphContext) -> dict[str, Any]:
    last = _last_message(state)
    messages: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    tools_used: list[str] = []
    warnings: list[str] = []
    chart: dict[str, Any] | None = None
    chart_kind: str | None = None

    for call in last.get("tool_calls") or []:
        name = call["function"]["name"]
        try:
            arguments = json.loads(call["function"].get("arguments") or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            outcome = ToolOutcome(
                name=name,
                arguments={},
                error=f"Invalid tool arguments: {exc}",
            )
        else:
            try:
                outcome = ctx.execute_tool(name, arguments)
            except Exception as exc:  # tool code must never crash the graph
                outcome = ToolOutcome(
                    name=name,
                    arguments=arguments,
                    error=f"{type(exc).__name__}: {exc}",
                )

        tools_used.append(name)
        messages.append({
            "role": "tool",
            "tool_call_id": call["id"],
            "name": name,
            "content": tool_message_content(outcome),
        })

        if outcome.error:
            warnings.append(f"Tool {name} could not provide data: {outcome.error}")
            continue

        if outcome.compact:
            tool_results.append(outcome.compact)
        if outcome.is_graph:
            chart = outcome.payload
            chart_kind = outcome.chart_kind
        for warning in (outcome.compact or {}).get("warnings") or []:
            warnings.append(str(warning))

    update: dict[str, Any] = {
        "messages": messages,
        "tool_results": tool_results,
        "tools_used": tools_used,
        "warnings": warnings,
        "rounds": state.get("rounds", 0) + 1,
    }
    if chart is not None:
        update["chart"] = chart
        update["chart_kind"] = chart_kind
    return update


def after_agent(state: ChatState) -> str:
    """Route after the agent turn: execute tools, analyse evidence, or answer."""
    if not _last_message(state).get("tool_calls"):
        return "analyse" if state.get("tool_results") else "format"
    if state.get("rounds", 0) >= state.get("max_rounds", 4):
        return "analyse"
    return "tools"


def after_tools(state: ChatState) -> str:
    """Continue gathering data, or analyse what was collected at the round limit."""
    return "analyse" if state.get("rounds", 0) >= state.get("max_rounds", 4) else "agent"


def _analysis_messages(state: ChatState) -> list[dict[str, Any]]:
    """Build the internal analysis call from the request and compact tool results.

    Only the current request and the collected compact results are sent: the
    conversation history and the chart payload are deliberately left out, so
    the analysis call stays small even for long comparisons.
    """
    request = {
        "user_request": state.get("user_query") or "",
        "tool_results": state.get("tool_results") or [],
        "warnings": state.get("warnings") or [],
    }
    return [
        {"role": "system", "content": ANALYSIS_PROMPT},
        {"role": "user", "content": json.dumps(request, ensure_ascii=False, default=str)},
    ]


def analyse_node(state: ChatState, ctx: ChatGraphContext) -> dict[str, Any]:
    """Interpret collected tool results against the original request (no tools)."""
    reply, _model = ctx.call_model(ctx.client, _analysis_messages(state), False)
    text = (reply.content or "").strip()
    if not text:
        from ..agent import ChatUnavailable

        raise ChatUnavailable("The assistant returned an empty analysis. Please try again.")
    analysis = _parse_structured(text)
    if analysis is None:
        # Keep non-JSON text as a summary so format stays deterministic.
        analysis = {"summary": text}
    return {"analysis": analysis}


# ---------------------------------------------------------------------------
# Deterministic answer formatting
# ---------------------------------------------------------------------------

_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _parse_structured(text: str) -> dict[str, Any] | None:
    """Parse an optional (fenced) JSON object from model text."""
    candidate = _JSON_FENCE.sub("", text.strip()).strip()
    if not candidate.startswith("{"):
        return None
    try:
        payload = json.loads(candidate)
    except (ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _as_list(value: Any) -> list[Any]:
    """Normalize a malformed singular field into a one-item list."""
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _render_structured(payload: dict[str, Any]) -> str:
    summary = str(payload.get("summary") or "").strip()
    bullets = _as_list(
        payload.get("bullets")
        or payload.get("key_points")
        or payload.get("findings")
    )
    caveats = _as_list(payload.get("caveats") or payload.get("notes"))

    lines: list[str] = []
    if summary:
        lines.append(summary)
    for bullet in bullets:
        if isinstance(bullet, dict):
            label = str(bullet.get("label") or bullet.get("title") or "").strip()
            text = str(bullet.get("text") or bullet.get("value") or "").strip()
            if label and text:
                lines.append(f"- **{label}:** {text}")
            elif text:
                lines.append(f"- {text}")
        elif str(bullet).strip():
            lines.append(f"- {str(bullet).strip()}")
    if caveats:
        lines.append("")
        lines.append("**Note:** " + " ".join(str(item).strip() for item in caveats))
    return "\n".join(lines).strip()


def format_answer(text: str) -> str:
    """Normalize the model's answer without adding new content.

    The system prompt already asks for 2-4 bullet points. This function keeps
    that formatting stable, supports an optional structured JSON answer, and
    strips accidental whitespace noise.
    """
    text = (text or "").strip()
    if not text:
        return ""

    structured = _parse_structured(text)
    if structured:
        rendered = _render_structured(structured)
        if rendered:
            return rendered

    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    normalized = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", normalized)


def format_analysis(analysis: dict[str, Any]) -> str:
    """Render the structured internal analysis without adding facts."""
    return _render_structured(analysis)


def format_node(state: ChatState, ctx: ChatGraphContext) -> dict[str, Any]:
    analysis = state.get("analysis")
    if isinstance(analysis, dict):
        answer = format_analysis(analysis)
    else:
        answer = format_answer(state.get("draft") or _last_assistant_content(state))
    if not answer:
        from ..agent import ChatUnavailable

        raise ChatUnavailable("The assistant returned an empty answer. Please try again.")
    return {"answer": answer, "draft": answer}


# ---------------------------------------------------------------------------
# Verification and persistence
# ---------------------------------------------------------------------------

def verify_node(state: ChatState, ctx: ChatGraphContext) -> dict[str, Any]:
    """Redact quoted rupee/percent values that are absent from tool data."""
    from ..agent import _collect_allowed_numbers, verify_answer

    answer = state.get("answer", "")
    if not ctx.cfg.get("redaction", True):
        return {"answer": answer, "redacted_count": 0}

    allowed = _collect_allowed_numbers(*state.get("tool_results") or [])
    answer, redacted_count = verify_answer(answer, allowed)
    update: dict[str, Any] = {"answer": answer, "redacted_count": redacted_count}
    if redacted_count:
        note = (
            "Some quoted values could not be verified against tool data and "
            "were replaced with “…”."
        )
        update["answer"] = f"{answer}\n\n⚠️ {note}"
        update["warnings"] = [note]
    return update


def persist_node(state: ChatState, ctx: ChatGraphContext) -> dict[str, Any]:
    answer = state.get("answer", "")
    if not answer:
        return {}
    append_message(
        state["session_id"],
        "assistant",
        answer,
        tools_used=state.get("tools_used"),
        chart_kind=state.get("chart_kind"),
    )
    return {}

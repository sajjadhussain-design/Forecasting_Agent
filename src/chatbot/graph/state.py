"""State and dependency container for the chatbot LangGraph."""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Literal, TypedDict


GuardDecision = Literal["allow", "reject", "clarify"]


class GuardResult(TypedDict):
    decision: GuardDecision
    reason: str
    message: str | None


class ChatState(TypedDict, total=False):
    """State passed between graph nodes.

    OpenAI-style message dictionaries are kept so the existing model call,
    tool records and tests continue to work unchanged.
    """

    # Input
    session_id: str
    user_query: str

    # Conversation. Nodes append assistant/tool messages to this list.
    messages: Annotated[list[dict[str, Any]], operator.add]

    # Guard outcome
    guard: GuardResult

    # Tool loop control
    rounds: int
    max_rounds: int

    # Tool results used for narration, charts and number verification
    tool_results: Annotated[list[dict[str, Any]], operator.add]
    tools_used: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    chart: dict[str, Any] | None
    chart_kind: str | None

    # Internal LLM analysis of collected tool results; format renders it.
    analysis: dict[str, Any] | None

    # Final answer
    draft: str | None
    answer: str
    redacted_count: int
    error: str | None


@dataclass(frozen=True)
class ChatGraphContext:
    """Runtime dependencies injected into graph nodes.

    Passing them explicitly keeps the nodes easy to test and keeps `agent.py`
    as the single place that owns configuration and the Groq client.
    """

    client: Any
    cfg: dict[str, Any]
    call_model: Callable[..., tuple[Any, str]]
    execute_tool: Callable[[str, dict[str, Any]], Any]

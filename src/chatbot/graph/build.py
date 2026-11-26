"""Compile the chatbot LangGraph."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    after_agent,
    after_tools,
    agent_node,
    analyse_node,
    format_node,
    guard_node,
    guard_reply_node,
    persist_node,
    tools_node,
    verify_node,
)
from .state import ChatGraphContext, ChatState


def _after_guard(state: ChatState) -> str:
    guard = state.get("guard") or {}
    return "agent" if guard.get("decision") == "allow" else "guard_reply"


def build_chat_graph(ctx: ChatGraphContext):
    """Build and compile the graph with runtime dependencies bound to nodes."""
    graph = StateGraph(ChatState)

    graph.add_node("guard", lambda state: guard_node(state, ctx))
    graph.add_node("guard_reply", lambda state: guard_reply_node(state, ctx))
    graph.add_node("agent", lambda state: agent_node(state, ctx))
    graph.add_node("tools", lambda state: tools_node(state, ctx))
    graph.add_node("analyse", lambda state: analyse_node(state, ctx))
    graph.add_node("format", lambda state: format_node(state, ctx))
    graph.add_node("verify", lambda state: verify_node(state, ctx))
    graph.add_node("persist", lambda state: persist_node(state, ctx))

    graph.add_edge(START, "guard")
    graph.add_conditional_edges(
        "guard",
        _after_guard,
        {"agent": "agent", "guard_reply": "guard_reply"},
    )
    graph.add_conditional_edges(
        "agent",
        after_agent,
        {"tools": "tools", "analyse": "analyse", "format": "format"},
    )
    graph.add_conditional_edges(
        "tools",
        after_tools,
        {"agent": "agent", "analyse": "analyse"},
    )
    graph.add_edge("analyse", "format")
    graph.add_edge("format", "verify")
    graph.add_edge("verify", "persist")
    graph.add_edge("guard_reply", "persist")
    graph.add_edge("persist", END)

    return graph.compile()

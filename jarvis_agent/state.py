"""LangGraph shared state."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State threaded through every node.

    messages          conversation + tool traffic (reducer appends)
    user_id           owning user
    session_id        conversation thread == checkpointer thread_id
    user_context      profile-derived context (address term, timezone, now)
    current_tasks     tasks touched this turn (for observability)
    action_logs       structured audit of tool executions
    pending_confirmation  set by the tool node when a high-priority overlap
                          needs a human yes/no; consumed by the confirm node
    """

    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    session_id: str
    user_context: dict[str, Any]
    current_tasks: list[dict[str, Any]]
    action_logs: list[dict[str, Any]]
    pending_confirmation: dict[str, Any] | None

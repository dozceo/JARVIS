"""LangGraph assembly.

Flow:
    START -> agent -> (tools | END)
    tools -> (confirm | agent)      # confirm only when pending_confirmation set
    confirm -> agent

The ``confirm`` node raises ``interrupt()`` which pauses the thread on the
checkpointer and surfaces a question to the voice layer. The next utterance
resumes the paused thread with the user's yes/no.
"""

from __future__ import annotations

import json
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from jarvis_agent.repository import TaskRepository
from jarvis_agent.schemas import Task
from jarvis_agent.state import AgentState
from jarvis_agent.utils import now_iso

log = logging.getLogger("jarvis.graph")

_AFFIRMATIVE = {"yes", "y", "confirm", "proceed", "do it", "go ahead", "sure", "yeah"}


def _jsonify(obj: object) -> str:
    return json.dumps(obj, default=str)


def build_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    repo: TaskRepository,
    checkpointer: BaseCheckpointSaver,
):
    """Compile the agent graph. ``llm`` must already be tool-bound."""

    tools_by_name = {t.name: t for t in tools}

    async def agent_node(state: AgentState) -> dict:
        response = await llm.ainvoke(state["messages"])
        return {"messages": [response]}

    async def tool_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)

        out_messages: list[ToolMessage] = []
        logs = list(state.get("action_logs", []))
        touched = list(state.get("current_tasks", []))
        pending: dict | None = None

        for call in last.tool_calls:
            name, args, cid = call["name"], call["args"], call["id"]

            # Allowlist enforcement — the real containment boundary.
            if name not in tools_by_name:
                logs.append({"tool": name, "status": "denied", "ts": now_iso()})
                out_messages.append(
                    ToolMessage(
                        content=_jsonify(
                            {"ok": False, "error": f"tool '{name}' not permitted"}
                        ),
                        tool_call_id=cid,
                        name=name,
                    )
                )
                continue

            try:
                result = await tools_by_name[name].ainvoke(args)
            except Exception as exc:  # noqa: BLE001 — normalize for the LLM
                log.error('{"lvl":"ERROR","evt":"tool_error","tool":"%s","err":"%s"}', name, exc)
                result = {"ok": False, "error": str(exc)}

            if isinstance(result, dict) and result.get("needs_confirmation"):
                # Hold this call open; the confirm node answers its tool_call_id.
                pending = {"tool_call_id": cid, "name": name, **result}
                logs.append({"tool": name, "status": "awaiting_confirmation", "ts": now_iso()})
                continue

            status = "ok" if (isinstance(result, dict) and result.get("ok", True)) else "error"
            logs.append({"tool": name, "status": status, "ts": now_iso()})
            if isinstance(result, dict) and "created" in result:
                touched.append(result["created"])
            out_messages.append(
                ToolMessage(content=_jsonify(result), tool_call_id=cid, name=name)
            )

        update: dict = {
            "messages": out_messages,
            "action_logs": logs,
            "current_tasks": touched,
        }
        if pending is not None:
            update["pending_confirmation"] = pending
        return update

    async def confirm_node(state: AgentState) -> dict:
        pc = state["pending_confirmation"]
        assert pc is not None

        # Pause the thread and hand the question to the voice layer.
        decision = interrupt(
            {
                "type": "conflict_confirmation",
                "question": pc.get("question"),
                "conflict": pc.get("conflict"),
                "proposed": pc.get("proposed"),
            }
        )

        approved = str(decision).strip().lower() in _AFFIRMATIVE
        if approved:
            task = Task(**pc["proposed"])
            created = await repo.create_task(task)
            payload = {
                "ok": True,
                "created": {
                    "id": created.id,
                    "title": created.title,
                    "start": created.start.isoformat(),
                    "end": created.end.isoformat(),
                },
            }
        else:
            payload = {"ok": False, "cancelled": True, "reason": "user_declined"}

        logs = list(state.get("action_logs", []))
        logs.append(
            {
                "tool": pc["name"],
                "status": "confirmed_write" if approved else "declined",
                "ts": now_iso(),
            }
        )
        return {
            "messages": [
                ToolMessage(
                    content=_jsonify(payload),
                    tool_call_id=pc["tool_call_id"],
                    name=pc["name"],
                )
            ],
            "action_logs": logs,
            "pending_confirmation": None,
        }

    # --- routing -----------------------------------------------------------

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    def route_after_tools(state: AgentState) -> str:
        return "confirm" if state.get("pending_confirmation") else "agent"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("confirm", confirm_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["tools", END])
    builder.add_conditional_edges("tools", route_after_tools, ["confirm", "agent"])
    builder.add_edge("confirm", "agent")

    return builder.compile(checkpointer=checkpointer)

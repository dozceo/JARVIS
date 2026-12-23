"""Public agent service — the seam the voice desktop app talks to.

One method: ``process_utterance``. It handles both fresh turns and resuming a
thread that is paused on a confirmation interrupt, persists conversational
history to Firestore, and always returns a well-formed ``TTSPayload``.
"""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from jarvis_agent.config import Settings, get_settings
from jarvis_agent.errors import JarvisError
from jarvis_agent.firestore_repo import FirestoreRepository, build_firestore_client
from jarvis_agent.graph import build_graph
from jarvis_agent.llm import build_llm, build_system_prompt
from jarvis_agent.repository import TaskRepository
from jarvis_agent.schemas import TTSPayload
from jarvis_agent.tools import build_tools
from jarvis_agent.utils import now_iso

log = logging.getLogger("jarvis.agent")


class JarvisAgent:
    def __init__(
        self,
        repo: TaskRepository,
        settings: Settings,
        checkpointer: BaseCheckpointSaver,
    ) -> None:
        self._repo = repo
        self._s = settings
        self._checkpointer = checkpointer

    def _config(self, session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}}

    async def process_utterance(
        self, user_id: str, session_id: str, text: str
    ) -> dict:
        """Handle one transcribed utterance; return the TTS payload as a dict.

        The desktop app feeds the STT transcript here and speaks
        ``payload["speech_response"]`` via its TTS engine.
        """
        config = self._config(session_id)

        # Build a per-user, per-turn graph (tools are bound to this user).
        tools = build_tools(self._repo, user_id)
        llm = build_llm(self._s, tools)
        graph = build_graph(llm, tools, self._repo, self._checkpointer)

        try:
            snapshot = await graph.aget_state(config)
            paused = bool(snapshot.next)

            if paused:
                # Resume a thread waiting on a confirmation interrupt.
                log.info('{"lvl":"INFO","evt":"resume","session":"%s"}', session_id)
                result = await graph.ainvoke(Command(resume=text), config)
            else:
                profile = await self._repo.get_profile(user_id)
                messages = [
                    SystemMessage(build_system_prompt(profile)),
                    HumanMessage(text),
                ]
                init: dict = {
                    "messages": messages,
                    "user_id": user_id,
                    "session_id": session_id,
                    "user_context": {
                        "address_term": profile.address_term,
                        "timezone": profile.timezone,
                        "now": now_iso(),
                    },
                    "current_tasks": [],
                    "action_logs": [],
                    "pending_confirmation": None,
                }
                result = await graph.ainvoke(init, config)

            # Did we hit an interrupt this turn? -> need voice confirmation.
            interrupts = result.get("__interrupt__")
            if interrupts:
                intr = interrupts[0].value
                await self._repo.append_history(user_id, session_id, "user", text)
                return TTSPayload(
                    speech_response=intr.get("question", "Shall I proceed?"),
                    status="needs_confirmation",
                    data=intr,
                ).model_dump()

            speech = self._last_ai_text(result["messages"])
            await self._repo.append_history(user_id, session_id, "user", text)
            await self._repo.append_history(user_id, session_id, "assistant", speech)
            return TTSPayload(speech_response=speech, status="success").model_dump()

        except JarvisError as exc:
            log.error('{"lvl":"ERROR","evt":"jarvis_error","code":"%s"}', exc.code)
            return TTSPayload(
                speech_response="I hit a problem completing that. Please try again.",
                status="error",
                data=exc.to_payload(),
            ).model_dump()
        except Exception as exc:  # noqa: BLE001 — never leak a stack trace to voice
            log.exception('{"lvl":"ERROR","evt":"unhandled"}')
            return TTSPayload(
                speech_response="Something went wrong on my end.",
                status="error",
                data={"error": str(exc)},
            ).model_dump()

    @staticmethod
    def _last_ai_text(messages: list) -> str:
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                content = msg.content
                if isinstance(content, list):  # some providers return parts
                    content = " ".join(
                        p.get("text", "") if isinstance(p, dict) else str(p)
                        for p in content
                    )
                return (content or "").strip() or "Done."
        return "Done."


def build_agent(
    *,
    repo: TaskRepository | None = None,
    settings: Settings | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> JarvisAgent:
    """Wire up a ready-to-use agent.

    Defaults construct a real Firestore repo and an in-process ``MemorySaver``.
    For multi-process durability, pass a persistent checkpointer (e.g.
    ``AsyncPostgresSaver``); durable task/history state already lives in
    Firestore per the schema.
    """
    settings = settings or get_settings()
    if repo is None:
        client = build_firestore_client(settings)
        repo = FirestoreRepository(client, settings)
    checkpointer = checkpointer or MemorySaver()
    return JarvisAgent(repo, settings, checkpointer)

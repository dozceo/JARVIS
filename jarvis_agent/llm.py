"""Gemini reasoning engine factory and system prompt construction."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI

from jarvis_agent.config import Settings
from jarvis_agent.schemas import UserProfile
from jarvis_agent.utils import now_iso

_SYSTEM_TEMPLATE = """You are JARVIS, an autonomous voice assistant for schedule and task management.

Context:
- Current UTC time: {now}
- User's timezone: {timezone}
- Address the user as "{address}".

Rules:
- Resolve relative times ("tomorrow afternoon", "2 PM") into concrete ISO-8601
  datetimes using the current time above, then call tools with those values.
- Prefer tools over guessing. Never invent tasks, ids, or times that a tool did
  not return.
- To reschedule or clear existing time, first list_tasks for that window.
- Keep spoken replies to one or two natural sentences — they are read aloud.
- If a tool reports needs_confirmation, do not restate the whole plan; the system
  will handle the confirmation prompt.
- After the work is done, reply with a concise spoken confirmation only.
"""


def build_system_prompt(profile: UserProfile) -> str:
    return _SYSTEM_TEMPLATE.format(
        now=now_iso(),
        timezone=profile.timezone,
        address=profile.address_term,
    )


def build_llm(settings: Settings, tools: list[BaseTool]) -> BaseChatModel:
    """Construct a tool-bound Gemini chat model."""
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key or None,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )
    return llm.bind_tools(tools)

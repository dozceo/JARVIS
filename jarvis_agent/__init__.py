"""JARVIS — an autonomous voice-driven schedule/task agent backend.

Public surface:
    from jarvis_agent import build_agent, JarvisAgent

Imports are lazy (PEP 562) so that pure-logic modules (schemas, operations,
safety) can be used without pulling in the LangChain/LangGraph stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = ["JarvisAgent", "build_agent"]
__version__ = "0.1.0"

if TYPE_CHECKING:
    from jarvis_agent.agent import JarvisAgent, build_agent


def __getattr__(name: str) -> Any:
    if name in {"JarvisAgent", "build_agent"}:
        from jarvis_agent import agent

        return getattr(agent, name)
    raise AttributeError(f"module 'jarvis_agent' has no attribute {name!r}")

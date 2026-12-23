"""Standardized errors. Every error can serialize to a graph-safe payload so the
LLM (and the voice layer) always receives a well-formed result instead of a raw
stack trace.
"""

from __future__ import annotations

from typing import Any


class JarvisError(Exception):
    """Base for all domain errors."""

    code = "jarvis_error"

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def to_payload(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error_code": self.code,
            "error": self.message,
            **({"details": self.details} if self.details else {}),
        }


class SafetyViolationError(JarvisError):
    """Raised when generated code/commands touch forbidden resources."""

    code = "safety_violation"


class FirestoreUnavailableError(JarvisError):
    """Firestore could not be reached after retries and cache could not serve."""

    code = "firestore_unavailable"


class LLMUnavailableError(JarvisError):
    """Gemini could not be reached after retries."""

    code = "llm_unavailable"


class CircuitOpenError(JarvisError):
    """A circuit breaker is open; the call was short-circuited."""

    code = "circuit_open"


class ValidationError(JarvisError):
    """Tool input failed validation."""

    code = "validation_error"

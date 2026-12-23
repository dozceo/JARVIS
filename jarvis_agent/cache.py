"""In-process resilience primitives: a TTL cache (offline read fallback) and a
minimal async circuit breaker. Kept dependency-free on purpose.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from jarvis_agent.errors import CircuitOpenError


class TTLCache:
    """Tiny time-boxed key/value store used to serve reads when Firestore is down."""

    def __init__(self, ttl_s: int) -> None:
        self._ttl = ttl_s
        self._store: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, value = item
        if self._ttl and time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        self._store[key] = (time.monotonic() + self._ttl, value)

    def invalidate(self, key: str) -> None:
        self._store.pop(key, None)


@dataclass
class CircuitBreaker:
    """Fail-fast breaker. Opens after ``fail_threshold`` consecutive failures and
    half-opens after ``reset_s`` to probe recovery.
    """

    name: str
    fail_threshold: int
    reset_s: float
    _failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)

    def _is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if time.monotonic() - self._opened_at >= self.reset_s:
            # half-open: allow one trial through
            self._opened_at = None
            self._failures = 0
            return False
        return True

    def guard(self) -> None:
        if self._is_open():
            raise CircuitOpenError(f"circuit '{self.name}' is open")

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.fail_threshold:
            self._opened_at = time.monotonic()

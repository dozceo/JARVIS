"""Firestore-backed implementation of :class:`TaskRepository`.

Resilience model:
  * Every call is wrapped in exponential backoff (``tenacity``).
  * A circuit breaker fails fast when Firestore is persistently down.
  * Reads fall back to a TTL cache when the datastore is unreachable.
  * Writes update the cache on success so a subsequent read survives an outage.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Awaitable, Callable, TypeVar

from google.cloud import firestore  # type: ignore
from google.cloud.firestore_v1.base_query import FieldFilter  # type: ignore
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from jarvis_agent.cache import CircuitBreaker, TTLCache
from jarvis_agent.config import Settings
from jarvis_agent.errors import FirestoreUnavailableError
from jarvis_agent.schemas import Task, TaskStatus, UserProfile
from jarvis_agent.utils import now_iso

log = logging.getLogger("jarvis.firestore")

T = TypeVar("T")

# Firestore/gRPC transient errors we consider retryable.
_RETRYABLE = (asyncio.TimeoutError, ConnectionError, OSError)


class FirestoreRepository:
    def __init__(self, client: firestore.AsyncClient, settings: Settings) -> None:
        self._db = client
        self._s = settings
        self._cache = TTLCache(settings.cache_ttl_s)
        self._breaker = CircuitBreaker(
            "firestore",
            settings.breaker_fail_threshold,
            settings.breaker_reset_s,
        )

    # -- internals ----------------------------------------------------------

    async def _call(self, op: Callable[[], Awaitable[T]]) -> T:
        """Run an async Firestore op through breaker + backoff + timeout."""
        self._breaker.guard()

        @retry(
            reraise=True,
            stop=stop_after_attempt(self._s.io_max_retries + 1),
            wait=wait_exponential(multiplier=self._s.io_backoff_base_s, max=8),
            retry=retry_if_exception_type(_RETRYABLE),
        )
        async def _runner() -> T:
            return await asyncio.wait_for(op(), timeout=self._s.io_timeout_s)

        try:
            result = await _runner()
        except Exception as exc:  # noqa: BLE001 — normalize to breaker + domain error
            self._breaker.record_failure()
            log.error('{"lvl":"ERROR","evt":"firestore_call_failed","err":"%s"}', exc)
            raise
        self._breaker.record_success()
        return result

    def _user(self, user_id: str):
        return self._db.collection("users").document(user_id)

    # -- profile ------------------------------------------------------------

    async def get_profile(self, user_id: str) -> UserProfile:
        cache_key = f"profile:{user_id}"
        try:
            snap = await self._call(
                lambda: self._user(user_id).collection("profile").document("main").get()
            )
            if snap.exists:
                profile = UserProfile(user_id=user_id, **snap.to_dict())
            else:
                profile = UserProfile(user_id=user_id)
            self._cache.set(cache_key, profile)
            return profile
        except Exception as exc:  # noqa: BLE001
            cached = self._cache.get(cache_key)
            if cached is not None:
                log.warning('{"lvl":"WARN","evt":"profile_cache_fallback"}')
                return cached
            # A profile is non-critical; degrade to defaults rather than crash.
            log.warning('{"lvl":"WARN","evt":"profile_default_fallback"}')
            return UserProfile(user_id=user_id)

    async def upsert_profile(self, profile: UserProfile) -> None:
        data = profile.model_dump(mode="json", exclude={"user_id"})
        await self._call(
            lambda: self._user(profile.user_id)
            .collection("profile")
            .document("main")
            .set(data, merge=True)
        )
        self._cache.set(f"profile:{profile.user_id}", profile)

    # -- tasks --------------------------------------------------------------

    async def list_tasks(
        self,
        user_id: str,
        range_start: datetime,
        range_end: datetime,
        *,
        include_cancelled: bool = False,
    ) -> list[Task]:
        cache_key = f"tasks:{user_id}"

        async def _query() -> list[Task]:
            col = self._user(user_id).collection("tasks")
            q = col.where(filter=FieldFilter("start", "<", range_end.isoformat()))
            tasks: list[Task] = []
            async for doc in q.stream():
                task = Task(**doc.to_dict())
                if task.end <= range_start:
                    continue  # ended before the window began
                if not include_cancelled and task.status == TaskStatus.CANCELLED:
                    continue
                tasks.append(task)
            tasks.sort(key=lambda t: t.start)
            return tasks

        try:
            tasks = await self._call(_query)
            self._cache.set(cache_key, tasks)
            return tasks
        except Exception as exc:  # noqa: BLE001
            cached: list[Task] | None = self._cache.get(cache_key)
            if cached is not None:
                filtered = [
                    t
                    for t in cached
                    if t.start < range_end and t.end > range_start
                ]
                log.warning('{"lvl":"WARN","evt":"tasks_cache_fallback"}')
                return filtered
            raise FirestoreUnavailableError("could not list tasks") from exc

    async def get_task(self, user_id: str, task_id: str) -> Task | None:
        snap = await self._call(
            lambda: self._user(user_id).collection("tasks").document(task_id).get()
        )
        return Task(**snap.to_dict()) if snap.exists else None

    async def create_task(self, task: Task) -> Task:
        await self._call(
            lambda: self._user(task.user_id)
            .collection("tasks")
            .document(task.id)
            .set(task.as_firestore())
        )
        self._cache.invalidate(f"tasks:{task.user_id}")
        return task

    async def update_task(self, task: Task) -> Task:
        await self._call(
            lambda: self._user(task.user_id)
            .collection("tasks")
            .document(task.id)
            .set(task.as_firestore())
        )
        self._cache.invalidate(f"tasks:{task.user_id}")
        return task

    async def set_status(
        self, user_id: str, task_id: str, status: TaskStatus
    ) -> None:
        await self._call(
            lambda: self._user(user_id)
            .collection("tasks")
            .document(task_id)
            .update({"status": status.value})
        )
        self._cache.invalidate(f"tasks:{user_id}")

    # -- session history ----------------------------------------------------

    async def append_history(
        self, user_id: str, session_id: str, role: str, content: str
    ) -> None:
        entry: dict[str, Any] = {"role": role, "content": content, "ts": now_iso()}
        await self._call(
            lambda: self._user(user_id)
            .collection("sessions")
            .document(session_id)
            .collection("history")
            .add(entry)
        )

    async def get_history(
        self, user_id: str, session_id: str, limit: int = 40
    ) -> list[dict]:
        async def _query() -> list[dict]:
            col = (
                self._user(user_id)
                .collection("sessions")
                .document(session_id)
                .collection("history")
                .order_by("ts")
                .limit(limit)
            )
            return [doc.to_dict() async for doc in col.stream()]

        try:
            return await self._call(_query)
        except Exception:  # noqa: BLE001 — history is best-effort context
            log.warning('{"lvl":"WARN","evt":"history_unavailable"}')
            return []


def build_firestore_client(settings: Settings) -> firestore.AsyncClient:
    """Construct the async client; honors the local emulator when configured."""
    import os

    if settings.firestore_emulator_host:
        os.environ["FIRESTORE_EMULATOR_HOST"] = settings.firestore_emulator_host
    return firestore.AsyncClient(project=settings.gcp_project_id or None)

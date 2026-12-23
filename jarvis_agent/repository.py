"""Persistence contract. Logic depends on this Protocol, never on Firestore
directly — so the real client and the in-memory test double are interchangeable.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from jarvis_agent.schemas import Task, TaskStatus, UserProfile


@runtime_checkable
class TaskRepository(Protocol):
    async def get_profile(self, user_id: str) -> UserProfile: ...

    async def upsert_profile(self, profile: UserProfile) -> None: ...

    async def list_tasks(
        self,
        user_id: str,
        range_start: datetime,
        range_end: datetime,
        *,
        include_cancelled: bool = False,
    ) -> list[Task]: ...

    async def get_task(self, user_id: str, task_id: str) -> Task | None: ...

    async def create_task(self, task: Task) -> Task: ...

    async def update_task(self, task: Task) -> Task: ...

    async def set_status(
        self, user_id: str, task_id: str, status: TaskStatus
    ) -> None: ...

    async def append_history(
        self, user_id: str, session_id: str, role: str, content: str
    ) -> None: ...

    async def get_history(
        self, user_id: str, session_id: str, limit: int = 40
    ) -> list[dict]: ...

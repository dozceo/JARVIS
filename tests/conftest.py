"""Test fixtures. ``FakeRepository`` is a faithful in-memory implementation of
the ``TaskRepository`` Protocol, so operations/graph logic can be tested with no
Firestore, no network, and no credentials.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from jarvis_agent.repository import TaskRepository
from jarvis_agent.schemas import Task, TaskStatus, UserProfile
from jarvis_agent.utils import intervals_overlap


class FakeRepository:
    def __init__(self) -> None:
        self.tasks: dict[str, Task] = {}
        self.profiles: dict[str, UserProfile] = {}
        self.history: list[dict] = []

    async def get_profile(self, user_id: str) -> UserProfile:
        return self.profiles.get(user_id, UserProfile(user_id=user_id))

    async def upsert_profile(self, profile: UserProfile) -> None:
        self.profiles[profile.user_id] = profile

    async def list_tasks(
        self,
        user_id: str,
        range_start: datetime,
        range_end: datetime,
        *,
        include_cancelled: bool = False,
    ) -> list[Task]:
        out = [
            t
            for t in self.tasks.values()
            if t.user_id == user_id
            and intervals_overlap(t.start, t.end, range_start, range_end)
            and (include_cancelled or t.status != TaskStatus.CANCELLED)
        ]
        return sorted(out, key=lambda t: t.start)

    async def get_task(self, user_id: str, task_id: str) -> Task | None:
        t = self.tasks.get(task_id)
        return t if t and t.user_id == user_id else None

    async def create_task(self, task: Task) -> Task:
        self.tasks[task.id] = task
        return task

    async def update_task(self, task: Task) -> Task:
        self.tasks[task.id] = task
        return task

    async def set_status(self, user_id: str, task_id: str, status: TaskStatus) -> None:
        if task_id in self.tasks:
            self.tasks[task_id] = self.tasks[task_id].model_copy(
                update={"status": status}
            )

    async def append_history(
        self, user_id: str, session_id: str, role: str, content: str
    ) -> None:
        self.history.append({"role": role, "content": content})

    async def get_history(
        self, user_id: str, session_id: str, limit: int = 40
    ) -> list[dict]:
        return self.history[-limit:]


@pytest.fixture
def repo() -> TaskRepository:
    return FakeRepository()

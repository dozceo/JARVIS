"""Core schedule operations as pure async functions over a ``TaskRepository``.

These contain all the business logic (conflict detection, clearing a window,
rescheduling) with zero dependency on LangChain/LangGraph — which makes them
directly unit-testable against the in-memory fake repository.

``create_task`` never silently overwrites a high-priority overlap: it returns a
``needs_confirmation`` result and writes nothing. The graph turns that into a
voice confirmation via an interrupt.
"""

from __future__ import annotations

from typing import Any

from jarvis_agent.repository import TaskRepository
from jarvis_agent.schemas import (
    CONFIRM_THRESHOLD,
    Task,
    TaskStatus,
)
from jarvis_agent.utils import intervals_overlap, parse_dt


def _summary(task: Task) -> dict[str, Any]:
    return {
        "id": task.id,
        "title": task.title,
        "start": task.start.isoformat(),
        "end": task.end.isoformat(),
        "priority": int(task.priority),
        "status": task.status.value,
    }


async def detect_conflicts(
    repo: TaskRepository, user_id: str, start: str, end: str
) -> dict[str, Any]:
    s, e = parse_dt(start), parse_dt(end)
    existing = await repo.list_tasks(user_id, s, e)
    conflicts = [
        _summary(t)
        for t in existing
        if t.status == TaskStatus.SCHEDULED
        and intervals_overlap(s, e, t.start, t.end)
    ]
    return {"ok": True, "conflicts": conflicts, "count": len(conflicts)}


async def create_task(
    repo: TaskRepository,
    user_id: str,
    *,
    title: str,
    start: str,
    end: str,
    priority: int,
    due_date: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Create a task. If it overlaps a HIGH+ priority task and ``force`` is False,
    return a confirmation request instead of writing.
    """
    proposed = Task(
        user_id=user_id,
        title=title,
        start=parse_dt(start),
        end=parse_dt(end),
        priority=priority,
        due_date=parse_dt(due_date) if due_date else None,
    )

    if not force:
        existing = await repo.list_tasks(user_id, proposed.start, proposed.end)
        blocking = [
            t
            for t in existing
            if t.status == TaskStatus.SCHEDULED
            and t.priority >= CONFIRM_THRESHOLD
            and intervals_overlap(proposed.start, proposed.end, t.start, t.end)
        ]
        if blocking:
            return {
                "ok": False,
                "needs_confirmation": True,
                "reason": "overlaps_high_priority",
                "conflict": [_summary(t) for t in blocking],
                # proposed is JSON so it round-trips cleanly through the graph.
                "proposed": proposed.model_dump(mode="json"),
                "question": (
                    f"That overlaps '{blocking[0].title}', which is high priority. "
                    "Shall I proceed and book it anyway?"
                ),
            }

    created = await repo.create_task(proposed)
    return {"ok": True, "created": _summary(created)}


async def list_tasks(
    repo: TaskRepository,
    user_id: str,
    *,
    range_start: str,
    range_end: str,
    include_cancelled: bool = False,
) -> dict[str, Any]:
    tasks = await repo.list_tasks(
        user_id,
        parse_dt(range_start),
        parse_dt(range_end),
        include_cancelled=include_cancelled,
    )
    return {"ok": True, "tasks": [_summary(t) for t in tasks], "count": len(tasks)}


async def delete_task(
    repo: TaskRepository, user_id: str, *, task_id: str
) -> dict[str, Any]:
    task = await repo.get_task(user_id, task_id)
    if task is None:
        return {"ok": False, "error": "task_not_found", "task_id": task_id}
    await repo.set_status(user_id, task_id, TaskStatus.CANCELLED)
    return {"ok": True, "cancelled": task_id}


async def clear_range(
    repo: TaskRepository, user_id: str, *, range_start: str, range_end: str
) -> dict[str, Any]:
    s, e = parse_dt(range_start), parse_dt(range_end)
    tasks = await repo.list_tasks(user_id, s, e)
    cleared: list[str] = []
    for t in tasks:
        if t.status != TaskStatus.SCHEDULED:
            continue
        await repo.set_status(user_id, t.id, TaskStatus.CANCELLED)
        cleared.append(t.id)
    return {"ok": True, "cleared": cleared, "count": len(cleared)}


async def reschedule_task(
    repo: TaskRepository,
    user_id: str,
    *,
    task_id: str,
    new_start: str,
    new_end: str,
) -> dict[str, Any]:
    task = await repo.get_task(user_id, task_id)
    if task is None:
        return {"ok": False, "error": "task_not_found", "task_id": task_id}
    updated = task.model_copy(
        update={"start": parse_dt(new_start), "end": parse_dt(new_end)}
    )
    await repo.update_task(updated)
    return {"ok": True, "rescheduled": _summary(updated)}

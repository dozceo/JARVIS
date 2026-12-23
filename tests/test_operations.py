"""Schedule operation tests, including the conflict-confirmation edge case."""

from __future__ import annotations

import pytest

from jarvis_agent import operations as ops
from jarvis_agent.schemas import Priority, Task, TaskStatus

USER = "user_1"

# Fixed reference window (all UTC).
TMR_2PM = "2026-07-08T14:00:00+00:00"
TMR_5PM = "2026-07-08T17:00:00+00:00"
TMR_3PM = "2026-07-08T15:00:00+00:00"
TMR_4PM = "2026-07-08T16:00:00+00:00"


async def _seed(repo, *, priority: Priority) -> Task:
    task = Task(
        user_id=USER,
        title="Board meeting",
        start=TMR_3PM,
        end=TMR_4PM,
        priority=priority,
    )
    return await repo.create_task(task)


@pytest.mark.asyncio
async def test_create_no_conflict_writes(repo) -> None:
    result = await ops.create_task(
        repo, USER, title="Deep work", start=TMR_2PM, end=TMR_5PM, priority=2
    )
    assert result["ok"] is True
    assert "created" in result
    assert len(repo.tasks) == 1


@pytest.mark.asyncio
async def test_high_priority_overlap_requests_confirmation(repo) -> None:
    await _seed(repo, priority=Priority.HIGH)
    result = await ops.create_task(
        repo, USER, title="Deep work", start=TMR_2PM, end=TMR_5PM, priority=2
    )
    assert result["ok"] is False
    assert result["needs_confirmation"] is True
    assert result["reason"] == "overlaps_high_priority"
    # Nothing new was written — only the seeded task exists.
    assert len(repo.tasks) == 1
    # Proposed task round-trips into a Task (confirm node relies on this).
    assert Task(**result["proposed"]).title == "Deep work"


@pytest.mark.asyncio
async def test_low_priority_overlap_proceeds(repo) -> None:
    await _seed(repo, priority=Priority.LOW)
    result = await ops.create_task(
        repo, USER, title="Deep work", start=TMR_2PM, end=TMR_5PM, priority=2
    )
    assert result["ok"] is True
    assert len(repo.tasks) == 2


@pytest.mark.asyncio
async def test_force_overrides_confirmation(repo) -> None:
    await _seed(repo, priority=Priority.CRITICAL)
    result = await ops.create_task(
        repo, USER, title="Deep work", start=TMR_2PM, end=TMR_5PM, priority=2, force=True
    )
    assert result["ok"] is True
    assert len(repo.tasks) == 2


@pytest.mark.asyncio
async def test_clear_range_cancels_scheduled(repo) -> None:
    await _seed(repo, priority=Priority.MEDIUM)
    result = await ops.clear_range(repo, USER, range_start=TMR_2PM, range_end=TMR_5PM)
    assert result["count"] == 1
    remaining = await ops.list_tasks(repo, USER, range_start=TMR_2PM, range_end=TMR_5PM)
    assert remaining["count"] == 0  # cancelled tasks excluded by default


@pytest.mark.asyncio
async def test_list_and_delete(repo) -> None:
    seeded = await _seed(repo, priority=Priority.MEDIUM)
    listed = await ops.list_tasks(repo, USER, range_start=TMR_2PM, range_end=TMR_5PM)
    assert listed["count"] == 1

    deleted = await ops.delete_task(repo, USER, task_id=seeded.id)
    assert deleted["ok"] is True
    assert repo.tasks[seeded.id].status == TaskStatus.CANCELLED


@pytest.mark.asyncio
async def test_reschedule(repo) -> None:
    seeded = await _seed(repo, priority=Priority.MEDIUM)
    result = await ops.reschedule_task(
        repo, USER, task_id=seeded.id, new_start=TMR_4PM, new_end=TMR_5PM
    )
    assert result["ok"] is True
    assert repo.tasks[seeded.id].start.isoformat() == TMR_4PM


@pytest.mark.asyncio
async def test_delete_missing_task(repo) -> None:
    result = await ops.delete_task(repo, USER, task_id="task_missing")
    assert result["ok"] is False
    assert result["error"] == "task_not_found"

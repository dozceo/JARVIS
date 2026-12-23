"""LangChain tool surface. Thin wrappers that bind the pure ``operations`` to a
repository + the current user, and expose typed args schemas to the LLM.

The set returned here IS the agent's capability allowlist — the tool executor
node refuses any call whose name is not in this registry.
"""

from __future__ import annotations

from langchain_core.tools import StructuredTool

from jarvis_agent import operations as ops
from jarvis_agent.repository import TaskRepository
from jarvis_agent.schemas import (
    ClearRangeInput,
    CreateTaskInput,
    DeleteTaskInput,
    DetectConflictInput,
    ListTasksInput,
    RescheduleInput,
)


def build_tools(repo: TaskRepository, user_id: str) -> list[StructuredTool]:
    """Return the bound tool list for one user."""

    async def _create(
        title: str, start: str, end: str, priority: int = 2, due_date: str | None = None
    ) -> dict:
        return await ops.create_task(
            repo,
            user_id,
            title=title,
            start=start,
            end=end,
            priority=priority,
            due_date=due_date,
        )

    async def _list(
        range_start: str, range_end: str, include_cancelled: bool = False
    ) -> dict:
        return await ops.list_tasks(
            repo,
            user_id,
            range_start=range_start,
            range_end=range_end,
            include_cancelled=include_cancelled,
        )

    async def _delete(task_id: str) -> dict:
        return await ops.delete_task(repo, user_id, task_id=task_id)

    async def _clear(range_start: str, range_end: str) -> dict:
        return await ops.clear_range(
            repo, user_id, range_start=range_start, range_end=range_end
        )

    async def _detect(start: str, end: str) -> dict:
        return await ops.detect_conflicts(repo, user_id, start, end)

    async def _reschedule(task_id: str, new_start: str, new_end: str) -> dict:
        return await ops.reschedule_task(
            repo, user_id, task_id=task_id, new_start=new_start, new_end=new_end
        )

    return [
        StructuredTool.from_function(
            coroutine=_create,
            name="create_task",
            description=(
                "Create a scheduled task/event. Provide ISO-8601 start and end. "
                "If it overlaps a high-priority task, this returns needs_confirmation "
                "and writes nothing until the user confirms."
            ),
            args_schema=CreateTaskInput,
        ),
        StructuredTool.from_function(
            coroutine=_list,
            name="list_tasks",
            description="List scheduled tasks overlapping an ISO-8601 time window.",
            args_schema=ListTasksInput,
        ),
        StructuredTool.from_function(
            coroutine=_delete,
            name="delete_task",
            description="Cancel a single task by id.",
            args_schema=DeleteTaskInput,
        ),
        StructuredTool.from_function(
            coroutine=_clear,
            name="clear_range",
            description="Cancel all scheduled tasks within an ISO-8601 time window.",
            args_schema=ClearRangeInput,
        ),
        StructuredTool.from_function(
            coroutine=_detect,
            name="detect_conflicts",
            description="Return scheduled tasks overlapping a proposed time window.",
            args_schema=DetectConflictInput,
        ),
        StructuredTool.from_function(
            coroutine=_reschedule,
            name="reschedule_task",
            description="Move a task to a new ISO-8601 start/end.",
            args_schema=RescheduleInput,
        ),
    ]

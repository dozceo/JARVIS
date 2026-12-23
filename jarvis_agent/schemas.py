"""Pydantic v2 schemas — strict, no loose ``Any`` on the domain models.

These are the Python equivalent of the project's Zod contracts: every task,
profile, and tool input is validated at the boundary.
"""

from __future__ import annotations

from datetime import datetime
from enum import IntEnum, StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from jarvis_agent.utils import new_id, now_utc, parse_dt


class Priority(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


# Overlaps at or above this priority require explicit user confirmation.
CONFIRM_THRESHOLD = Priority.HIGH


class TaskStatus(StrEnum):
    SCHEDULED = "scheduled"
    DONE = "done"
    CANCELLED = "cancelled"


class Task(BaseModel):
    id: str = Field(default_factory=lambda: new_id("task"))
    user_id: str
    title: str = Field(min_length=1, max_length=280)
    start: datetime
    end: datetime
    due_date: datetime | None = None
    status: TaskStatus = TaskStatus.SCHEDULED
    priority: Priority = Priority.MEDIUM
    created_at: datetime = Field(default_factory=now_utc)

    @field_validator("start", "end", "due_date", "created_at", mode="before")
    @classmethod
    def _coerce_dt(cls, v: Any) -> Any:
        return parse_dt(v) if isinstance(v, str) else v

    @model_validator(mode="after")
    def _end_after_start(self) -> "Task":
        if self.end < self.start:
            raise ValueError("end must be >= start")
        return self

    def as_firestore(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class UserProfile(BaseModel):
    user_id: str
    wake_word: str = "jarvis"
    address_term: str = "sir"  # how JARVIS refers to the user
    timezone: str = "UTC"
    preferences: dict[str, Any] = Field(default_factory=dict)


# --- Tool input contracts ---------------------------------------------------


class CreateTaskInput(BaseModel):
    title: str = Field(min_length=1, description="Human-readable task/event title.")
    start: str = Field(description="ISO-8601 start datetime.")
    end: str = Field(description="ISO-8601 end datetime.")
    priority: Priority = Priority.MEDIUM
    due_date: str | None = None


class ListTasksInput(BaseModel):
    range_start: str = Field(description="ISO-8601 window start (inclusive).")
    range_end: str = Field(description="ISO-8601 window end (exclusive).")
    include_cancelled: bool = False


class DeleteTaskInput(BaseModel):
    task_id: str


class ClearRangeInput(BaseModel):
    range_start: str
    range_end: str


class DetectConflictInput(BaseModel):
    start: str
    end: str


class RescheduleInput(BaseModel):
    task_id: str
    new_start: str
    new_end: str


class TTSPayload(BaseModel):
    """The exact shape handed to the Text-to-Speech engine."""

    speech_response: str
    status: str  # "success" | "needs_confirmation" | "error"
    data: dict[str, Any] | None = None

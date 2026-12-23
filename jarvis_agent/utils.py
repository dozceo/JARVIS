"""Pure helpers: time parsing, interval overlap, priority ranking, ids."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_iso() -> str:
    return now_utc().isoformat()


def new_id(prefix: str = "task") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def parse_dt(value: str | datetime) -> datetime:
    """Parse an ISO-8601 string (or pass a datetime through) into an aware UTC dt."""
    if isinstance(value, datetime):
        dt = value
    else:
        # Accept trailing 'Z' which fromisoformat historically choked on.
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def intervals_overlap(
    a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime
) -> bool:
    """Half-open overlap: [a_start, a_end) intersects [b_start, b_end)."""
    return a_start < b_end and b_start < a_end

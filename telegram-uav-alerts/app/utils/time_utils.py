from __future__ import annotations

from datetime import datetime, timezone


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def format_local_time(dt: datetime | None) -> str:
    if not dt:
        return ""
    return dt.strftime("%H:%M")


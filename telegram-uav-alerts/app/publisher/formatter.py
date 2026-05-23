from __future__ import annotations

from datetime import datetime

from app.locations.resolver import ResolvedLocation
from app.utils.arabic_text import strip_tashkeel


def format_alert(
    locations: list[ResolvedLocation],
    source_channel: str,
    telegram_date: datetime | None,
    no_location: bool = False,
) -> str:
    lines = ["🚨 تحليق مسير", ""]
    if locations:
        for location in locations:
            lines.append(f"• {strip_tashkeel(location.name_ar)}")
    elif no_location:
        lines.append("• منطقة لبنانية غير مؤكدة")
    return "\n".join(lines).strip()

from __future__ import annotations

from hashlib import sha256

from app.utils.arabic_text import normalize_for_match


def message_hash(*parts: str | None) -> str:
    joined = "\n".join(normalize_for_match(part or "") for part in parts)
    return sha256(joined.encode("utf-8")).hexdigest()


def alert_fingerprint(alert_type: str, location_names: list[str], text: str = "") -> str:
    locations = "|".join(sorted(normalize_for_match(name) for name in location_names))
    return message_hash(alert_type, locations, text[:500])


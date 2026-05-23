from __future__ import annotations

import re

from app.utils.arabic_text import normalize_for_match


EN_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
SPACE_RE = re.compile(r"\s+")


def normalize_location_name(value: str | None) -> str:
    value = value or ""
    if is_probably_arabic(value):
        return normalize_for_match(value)
    return normalize_english_alias(value)


def normalize_english_alias(value: str | None) -> str:
    text = (value or "").lower()
    text = EN_PUNCT_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def is_probably_arabic(value: str) -> bool:
    return any("\u0600" <= ch <= "\u06FF" for ch in value or "")

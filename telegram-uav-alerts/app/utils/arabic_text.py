from __future__ import annotations

import re
import unicodedata


TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF]")
SPACE_RE = re.compile(r"\s+")


def strip_tashkeel(text: str) -> str:
    return TASHKEEL_RE.sub("", text or "")


def normalize_arabic(text: str, aggressive_teh_marbuta: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = strip_tashkeel(text)
    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ـ": "",
        "،": " ",
        "؛": " ",
        "؟": " ",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    if aggressive_teh_marbuta:
        text = text.replace("ة", "ه")
    text = PUNCT_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip().lower()


def normalize_for_match(text: str) -> str:
    return normalize_arabic(text, aggressive_teh_marbuta=True)


def tokenize(text: str) -> list[str]:
    normalized = normalize_arabic(text)
    return [token for token in normalized.split() if token]


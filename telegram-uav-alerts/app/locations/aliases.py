from __future__ import annotations

from app.locations.normalizer import normalize_location_name


COMMON_AR_VARIANTS = {
    "ال": "",
    "بلدة ": "",
    "مدينة ": "",
    "قرية ": "",
}


def generated_aliases(name_ar: str | None, name_en: str | None) -> set[tuple[str, str]]:
    aliases: set[tuple[str, str]] = set()
    for value, lang in ((name_ar, "ar"), (name_en, "en")):
        if not value:
            continue
        cleaned = value.strip()
        aliases.add((cleaned, lang))
        normalized = normalize_location_name(cleaned)
        if normalized.startswith("ال") and len(normalized) > 3:
            aliases.add((normalized[2:], lang))
        for prefix, replacement in COMMON_AR_VARIANTS.items():
            if cleaned.startswith(prefix):
                aliases.add((cleaned.replace(prefix, replacement, 1).strip(), lang))
    return {(alias, lang) for alias, lang in aliases if alias and normalize_location_name(alias)}


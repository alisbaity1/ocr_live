from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

from app.locations.normalizer import is_probably_arabic, normalize_location_name


ALIAS_SPLIT_RE = re.compile(r"\s*/\s*")
BORDER_DISTRICTS = {"bent jbeil", "bent jbayl", "marjaayoun", "marjayoun", "hasbaya"}
DAHIEH_KEYWORDS = {
    "dahieh",
    "dahiyeh",
    "dahiye",
    "southern suburbs",
    "haret hreik",
    "ghobeiry",
    "ghobeire",
    "bourj el barajneh",
    "borj el brajne",
    "burj al barajneh",
    "chiah",
    "lailake",
    "laylaki",
    "roueiss",
    "bir el abed",
    "mraije",
    "mreijeh",
    "tahouitet el ghadir",
    "hay el sellom",
    "jnah",
    "ouzaai",
}


@dataclass(frozen=True)
class TxtLocation:
    arabic_aliases: list[str]
    english_aliases: list[str]
    latitude: float
    longitude: float
    district_en: str
    district_ar: str
    governorate_en: str
    governorate_ar: str
    pcode: str
    priority_score: int


def import_txt(path: Path) -> tuple[int, int]:
    from sqlalchemy import select

    from app.config import load_settings
    from app.db.database import create_session_factory, session_scope
    from app.db.models import LebanonLocation

    settings = load_settings()
    session_factory = create_session_factory(settings)
    parsed = list(parse_txt(path))
    aliases_imported = 0
    with session_scope(session_factory) as session:
        for item in parsed:
            location = session.scalar(select(LebanonLocation).where(LebanonLocation.pcode == item.pcode))
            if not location:
                location = LebanonLocation(
                    primary_name_ar=item.arabic_aliases[0],
                    primary_name_en=item.english_aliases[0] if item.english_aliases else None,
                    latitude=item.latitude,
                    longitude=item.longitude,
                    district_en=item.district_en,
                    district_ar=item.district_ar,
                    governorate_en=item.governorate_en,
                    governorate_ar=item.governorate_ar,
                    pcode=item.pcode,
                    priority_score=item.priority_score,
                )
                session.add(location)
                session.flush()
            else:
                location.primary_name_ar = item.arabic_aliases[0]
                location.primary_name_en = item.english_aliases[0] if item.english_aliases else None
                location.latitude = item.latitude
                location.longitude = item.longitude
                location.district_en = item.district_en
                location.district_ar = item.district_ar
                location.governorate_en = item.governorate_en
                location.governorate_ar = item.governorate_ar
                location.priority_score = item.priority_score
                session.flush()
            aliases_imported += upsert_aliases(
                session,
                location.id,
                item.arabic_aliases,
                item.english_aliases,
                item.district_ar,
            )
    return len(parsed), aliases_imported


def parse_txt(path: Path) -> list[TxtLocation]:
    text = path.read_text(encoding="utf-8-sig")
    rows: list[TxtLocation] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line.startswith("-"):
            continue
        columns = [part.strip() for part in line[1:].strip().split("|")]
        if len(columns) != 6:
            raise ValueError(f"line {line_no}: expected 6 pipe-separated columns, got {len(columns)}")
        arabic_aliases = split_aliases(columns[0])
        english_aliases = split_aliases(columns[1])
        if not arabic_aliases:
            raise ValueError(f"line {line_no}: missing Arabic aliases")
        latitude, longitude = parse_coordinates(columns[2], line_no)
        district_en, district_ar = parse_bilingual(columns[3])
        governorate_en, governorate_ar = parse_bilingual(columns[4])
        pcode = columns[5].strip()
        if not pcode:
            raise ValueError(f"line {line_no}: missing pcode")
        rows.append(
            TxtLocation(
                arabic_aliases=arabic_aliases,
                english_aliases=english_aliases,
                latitude=latitude,
                longitude=longitude,
                district_en=district_en,
                district_ar=district_ar,
                governorate_en=governorate_en,
                governorate_ar=governorate_ar,
                pcode=pcode,
                priority_score=priority_for(governorate_en, district_en, arabic_aliases, english_aliases),
            )
        )
    return rows


def split_aliases(value: str) -> list[str]:
    seen: set[str] = set()
    aliases: list[str] = []
    for alias in ALIAS_SPLIT_RE.split(value or ""):
        alias = re.sub(r"\s+", " ", alias).strip()
        normalized = normalize_location_name(alias)
        if not alias or not normalized or normalized in seen:
            continue
        seen.add(normalized)
        aliases.append(alias)
    return aliases


def parse_coordinates(value: str, line_no: int) -> tuple[float, float]:
    pieces = [piece.strip() for piece in value.split(",")]
    if len(pieces) != 2:
        raise ValueError(f"line {line_no}: invalid coordinate column")
    return float(pieces[0]), float(pieces[1])


def parse_bilingual(value: str) -> tuple[str, str]:
    parts = split_aliases(value)
    english = ""
    arabic = ""
    for part in parts:
        if is_probably_arabic(part):
            arabic = part
        elif not english:
            english = part
    return english, arabic


def priority_for(
    governorate_en: str,
    district_en: str,
    arabic_aliases: list[str] | None = None,
    english_aliases: list[str] | None = None,
) -> int:
    alias_text = normalize_location_name(" ".join([*(arabic_aliases or []), *(english_aliases or [])]))
    if any(keyword in alias_text for keyword in DAHIEH_KEYWORDS):
        return 120
    district_norm = normalize_location_name(district_en)
    governorate_norm = normalize_location_name(governorate_en)
    if district_norm in BORDER_DISTRICTS:
        return 110
    if governorate_norm in {"baalbek hermel", "baalbek el hermel"}:
        return 125
    if governorate_norm == "beirut":
        return 105
    if governorate_norm == "bekaa":
        return 108
    if district_norm == "baabda" and governorate_norm == "mount lebanon":
        return 112
    if governorate_norm == "mount lebanon":
        return 104
    if governorate_norm == "el nabatieh":
        return 100
    if governorate_norm == "south":
        return 95
    return 90


def upsert_aliases(
    session,
    location_id: int,
    arabic_aliases: list[str],
    english_aliases: list[str],
    district_ar: str,
) -> int:
    inserted = 0
    seen_normalized: set[str] = set()
    for idx, alias in enumerate(arabic_aliases):
        inserted += upsert_alias(
            session,
            location_id,
            alias,
            "ar",
            "txt_primary_ar" if idx == 0 else "txt_exact_ar",
            1.0 if idx == 0 else 0.98,
            seen_normalized,
        )
    for idx, alias in enumerate(english_aliases):
        inserted += upsert_alias(
            session,
            location_id,
            alias,
            "en",
            "txt_primary_en" if idx == 0 else "txt_exact_en",
            1.0 if idx == 0 else 0.98,
            seen_normalized,
        )
    for alias in arabic_aliases:
        inserted += upsert_generated_al_aliases(session, location_id, alias, seen_normalized)
        inserted += upsert_generated_context_aliases(session, location_id, alias, district_ar, seen_normalized)
        inserted += upsert_generated_prefix_aliases(session, location_id, alias, seen_normalized)
    return inserted


def upsert_generated_al_aliases(
    session,
    location_id: int,
    alias: str,
    seen_normalized: set[str],
) -> int:
    normalized = normalize_location_name(alias)
    if not normalized:
        return 0
    generated: str | None = None
    if normalized.startswith("ال") and len(normalized) > 3:
        generated = alias[2:].strip() if alias.startswith("ال") else normalized[2:].strip()
    elif is_probably_arabic(alias):
        generated = f"ال{alias}".strip()
    if not generated or normalize_location_name(generated) == normalized:
        return 0
    return upsert_alias(session, location_id, generated, "ar", "txt_generated_al", 0.92, seen_normalized)


def upsert_generated_context_aliases(
    session,
    location_id: int,
    alias: str,
    district_ar: str,
    seen_normalized: set[str],
) -> int:
    if not district_ar or not is_probably_arabic(alias):
        return 0
    normalized = normalize_location_name(alias)
    district_norm = normalize_location_name(district_ar)
    if not normalized.endswith(f" {district_norm}"):
        return 0
    shortened = alias[: -len(district_ar)].strip()
    if len(normalize_location_name(shortened)) < 3:
        return 0
    inserted = upsert_alias(session, location_id, shortened, "ar", "txt_generated_context", 0.88, seen_normalized)
    inserted += upsert_generated_al_aliases(session, location_id, shortened, seen_normalized)
    return inserted


def upsert_generated_prefix_aliases(
    session,
    location_id: int,
    alias: str,
    seen_normalized: set[str],
) -> int:
    normalized = normalize_location_name(alias)
    prefixes = ["المزرعة ", "مزرعة ", "الحي ", "حي "]
    for prefix in prefixes:
        prefix_norm = normalize_location_name(prefix)
        if normalized.startswith(prefix_norm) and len(normalized) > len(prefix_norm) + 2:
            shortened = alias[len(prefix) :].strip() if alias.startswith(prefix) else normalized[len(prefix_norm) :].strip()
            inserted = upsert_alias(session, location_id, shortened, "ar", "txt_generated_prefix", 0.88, seen_normalized)
            inserted += upsert_generated_al_aliases(session, location_id, shortened, seen_normalized)
            return inserted
    return 0


def upsert_alias(
    session,
    location_id: int,
    alias: str,
    language: str,
    source: str,
    confidence_weight: float,
    seen_normalized: set[str],
) -> int:
    from sqlalchemy import select

    from app.db.models import LocationAlias

    alias_normalized = normalize_location_name(alias)
    if not alias_normalized:
        return 0
    if alias_normalized in seen_normalized:
        return 0
    existing = session.scalar(
        select(LocationAlias).where(
            LocationAlias.location_id == location_id,
            LocationAlias.alias_normalized == alias_normalized,
        )
    )
    if existing:
        seen_normalized.add(alias_normalized)
        if confidence_weight > float(existing.confidence_weight):
            existing.alias = alias
            existing.language = language
            existing.source = source
            existing.confidence_weight = confidence_weight
        return 0
    session.add(
        LocationAlias(
            location_id=location_id,
            alias=alias,
            alias_normalized=alias_normalized,
            language=language,
            confidence_weight=confidence_weight,
            source=source,
        )
    )
    seen_normalized.add(alias_normalized)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Import South + El Nabatieh TXT localities.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    locations, aliases = import_txt(args.path)
    print(f"Imported/updated {locations} locations")
    print(f"Imported {aliases} new aliases")


if __name__ == "__main__":
    main()

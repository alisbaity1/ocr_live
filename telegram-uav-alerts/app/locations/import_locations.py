from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sqlalchemy import select

from app.config import load_settings
from app.db.database import create_session_factory, session_scope
from app.db.models import LebanonLocation, LocationAlias
from app.locations.aliases import generated_aliases
from app.locations.normalizer import is_probably_arabic, normalize_location_name


FIELD_ALIASES = {
    "name_ar": ["primary_name_ar", "name_ar", "arabic_name", "nameArabic", "arabic"],
    "name_en": ["primary_name_en", "name_en", "english_name", "nameEnglish", "english", "name"],
    "governorate_ar": ["governorate_ar", "mohafaza_ar"],
    "governorate_en": ["governorate_en", "mohafaza_en", "governorate"],
    "district_ar": ["district_ar", "qada_ar"],
    "district_en": ["district_en", "qada_en", "district"],
    "latitude": ["latitude", "lat"],
    "longitude": ["longitude", "lng", "lon", "longitude"],
    "pcode": ["pcode"],
    "priority": ["priority_score", "priority"],
}


def _get(row: dict[str, str], field: str, default: str = "") -> str:
    for key in FIELD_ALIASES[field]:
        if key in row and row[key] is not None:
            return str(row[key]).strip()
    return default


def import_csv(path: Path) -> int:
    settings = load_settings()
    session_factory = create_session_factory(settings)
    imported = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        with session_scope(session_factory) as session:
            for row in reader:
                name_ar = _get(row, "name_ar")
                name_en = _get(row, "name_en")
                lat = _get(row, "latitude")
                lng = _get(row, "longitude")
                if not (name_ar or name_en) or not lat or not lng:
                    continue
                if not name_ar and is_probably_arabic(name_en):
                    name_ar, name_en = name_en, ""
                existing = session.scalar(
                    select(LebanonLocation).where(
                        LebanonLocation.primary_name_ar == (name_ar or name_en),
                        LebanonLocation.latitude == lat,
                        LebanonLocation.longitude == lng,
                    )
                )
                location = existing or LebanonLocation(
                    primary_name_ar=name_ar or name_en,
                    primary_name_en=name_en or None,
                    latitude=float(lat),
                    longitude=float(lng),
                )
                location.governorate_ar = _get(row, "governorate_ar") or None
                location.governorate_en = _get(row, "governorate_en") or None
                location.district_ar = _get(row, "district_ar") or None
                location.district_en = _get(row, "district_en") or None
                location.pcode = _get(row, "pcode") or None
                location.priority_score = int(_get(row, "priority", "0") or 0)
                session.add(location)
                session.flush()
                for alias, language in generated_aliases(location.primary_name_ar, location.primary_name_en):
                    alias_norm = normalize_location_name(alias)
                    exists = session.scalar(
                        select(LocationAlias).where(
                            LocationAlias.location_id == location.id,
                            LocationAlias.alias_normalized == alias_norm,
                        )
                    )
                    if not exists:
                        session.add(
                            LocationAlias(
                                location_id=location.id,
                                alias=alias,
                                alias_normalized=alias_norm,
                                language=language if language in {"ar", "en"} else "mixed",
                                confidence_weight=1.0,
                                source="csv_import",
                            )
                        )
                imported += 1
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Lebanon locations CSV.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    count = import_csv(args.path)
    print(f"Imported/updated {count} locations")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import re

from app.locations.resolver import LocationResolver, ResolvedLocation
from app.locations.ocr_aliases import apply_ocr_aliases
from app.utils.arabic_text import normalize_arabic


SEPARATOR_RE = re.compile(r"[\n،,;/|•\-]+")


class LocationExtractor:
    def __init__(self, resolver: LocationResolver, min_confidence: int):
        self.resolver = resolver
        self.min_confidence = min_confidence

    def extract(self, text: str) -> list[ResolvedLocation]:
        texts = [apply_ocr_aliases(text or "")]
        texts.extend(self._extract_openai_names(text))
        chunks = self._prioritized_chunks("\n".join(texts))
        resolved: dict[int, ResolvedLocation] = {}
        for chunk in chunks:
            for location in self.resolver.resolve_candidates(chunk, self.min_confidence):
                previous = resolved.get(location.location_id)
                if previous is None or location.confidence > previous.confidence:
                    resolved[location.location_id] = location
        return self._suppress_contained_locations(
            sorted(resolved.values(), key=lambda item: (-item.confidence, item.name_ar)),
            "\n".join(texts),
        )

    @staticmethod
    def _prioritized_chunks(text: str) -> list[str]:
        chunks = [chunk.strip() for chunk in SEPARATOR_RE.split(text or "") if chunk.strip()]
        normalized = normalize_arabic(text)
        if any(word in normalized for word in ("المناطق", "فوق", "اجواء", "تحليق")):
            chunks.insert(0, text)
        return chunks or [text]

    @staticmethod
    def _extract_openai_names(text: str) -> list[str]:
        try:
            payload = json.loads(text)
        except Exception:
            return []
        locations = payload.get("locations") or []
        return [str(item.get("name", "")) for item in locations if item.get("confidence", 0) >= 70]

    @staticmethod
    def _suppress_contained_locations(locations: list[ResolvedLocation], text: str) -> list[ResolvedLocation]:
        from app.locations.normalizer import normalize_location_name

        normalized_text = normalize_location_name(text)
        kept: list[ResolvedLocation] = []
        for candidate in locations:
            candidate_alias = normalize_location_name(candidate.matched_alias_normalized)
            candidate_occurrences = LocationExtractor._count_alias_occurrences(candidate_alias, normalized_text)
            contained_occurrences = 0
            suppress = False
            for other in locations:
                if other.location_id == candidate.location_id:
                    continue
                other_alias = normalize_location_name(other.matched_alias_normalized)
                if len(other_alias) <= len(candidate_alias):
                    continue
                if LocationExtractor._contains_alias_phrase(other_alias, candidate_alias):
                    contained_occurrences += LocationExtractor._count_alias_occurrences(other_alias, normalized_text)
                if contained_occurrences >= candidate_occurrences > 0:
                    suppress = True
                    break
            if not suppress:
                kept.append(candidate)
        return kept

    @staticmethod
    def _contains_alias_phrase(long_alias: str, short_alias: str) -> bool:
        return bool(re.search(rf"(^|\s){re.escape(short_alias)}(\s|$)", long_alias))

    @staticmethod
    def _count_alias_occurrences(alias: str, normalized_text: str) -> int:
        if not alias:
            return 0
        plain = re.findall(rf"(^|\s){re.escape(alias)}(\s|$)", normalized_text)
        prefixed = re.findall(rf"(^|\s)[وف]{re.escape(alias)}(\s|$)", normalized_text)
        return len(plain) + len(prefixed)

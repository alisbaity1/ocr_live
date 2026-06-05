from __future__ import annotations

import json
import re

from app.locations.resolver import LocationResolver, ResolvedLocation
from app.locations.ocr_aliases import apply_ocr_aliases
from app.locations.ocr_corrections import apply_ocr_corrections
from app.locations.generic_tokens import suppress_generic_standalone_locations
from app.utils.arabic_text import normalize_arabic


SEPARATOR_RE = re.compile(r"[\n،,;/|•\-\+:]+")


class LocationExtractor:
    def __init__(
        self,
        resolver: LocationResolver,
        min_confidence: int,
        fuzzy_threshold: int = 94,
        debug: bool = False,
        debug_source: str = "message",
    ):
        self.resolver = resolver
        self.min_confidence = min_confidence
        self.fuzzy_threshold = fuzzy_threshold
        self.debug = debug
        self.debug_source = debug_source

    def extract(self, text: str) -> list[ResolvedLocation]:
        corrected_text, correction_notes = apply_ocr_corrections(apply_ocr_aliases(text or ""))
        texts = [corrected_text]
        texts.extend(self._extract_openai_names(text))
        chunks = self._prioritized_chunks("\n".join(texts))
        resolved: dict[int, ResolvedLocation] = {}
        unresolved: list[str] = []
        for chunk in chunks:
            chunk_locations = self.resolver.resolve_candidates(
                chunk,
                self.min_confidence,
                101,
            )
            if not chunk_locations and self._allow_fuzzy_for_chunk(chunk):
                chunk_locations = self.resolver.resolve_candidates(
                    chunk,
                    self.min_confidence,
                    self.fuzzy_threshold,
                )
            if not chunk_locations and self._looks_like_candidate(chunk):
                unresolved.append(chunk)
            for location in chunk_locations:
                previous = resolved.get(location.location_id)
                if previous is None or location.confidence > previous.confidence:
                    resolved[location.location_id] = location
        final = self._suppress_contained_locations(
            sorted(resolved.values(), key=lambda item: (-item.confidence, item.name_ar)),
            "\n".join(texts),
        )
        final = suppress_generic_standalone_locations(final)
        if self.debug:
            self._write_debug_report("\n".join(texts), chunks, unresolved, list(resolved.values()), final, correction_notes)
        return final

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

    @staticmethod
    def _looks_like_candidate(value: str) -> bool:
        normalized = normalize_arabic(value)
        if len(normalized) < 3 or len(normalized) > 80:
            return False
        return any("\u0600" <= ch <= "\u06FF" for ch in normalized)

    @staticmethod
    def _allow_fuzzy_for_chunk(value: str) -> bool:
        normalized = normalize_arabic(value)
        if not normalized:
            return False
        words = normalized.split()
        arabic_chars = sum(1 for char in normalized if "\u0600" <= char <= "\u06FF")
        letters = sum(1 for char in normalized if char.isalpha())
        mostly_arabic = bool(letters) and arabic_chars / max(letters, 1) >= 0.75
        return mostly_arabic and len(normalized) <= 42 and len(words) <= 5

    def _write_debug_report(
        self,
        merged_text: str,
        chunks: list[str],
        unresolved: list[str],
        resolved_before_suppression: list[ResolvedLocation],
        resolved_final: list[ResolvedLocation],
        correction_notes: list[str],
    ) -> None:
        from pathlib import Path
        import json

        try:
            log_dir = Path("runtime") / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "source": self.debug_source,
                "corrections": correction_notes,
                "merged_text": merged_text,
                "candidate_phrases": chunks,
                "unresolved_candidates": unresolved,
                "resolved_before_suppression": [
                    {"name": loc.name_ar, "alias": loc.matched_alias_normalized, "confidence": loc.confidence}
                    for loc in resolved_before_suppression
                ],
                "resolved_final": [
                    {"name": loc.name_ar, "alias": loc.matched_alias_normalized, "confidence": loc.confidence}
                    for loc in resolved_final
                ],
            }
            with (log_dir / "unresolved_locations.log").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

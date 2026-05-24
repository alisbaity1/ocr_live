from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

from app.db.models import LebanonLocation, LocationAlias
from app.locations.normalizer import normalize_location_name


GENERIC_WORDS = {
    "جنوب",
    "لبنان",
    "شمال",
    "شرق",
    "غرب",
    "منطقة",
    "مناطق",
    "اجواء",
    "تحليق",
    "مسيرة",
    "مسيره",
    "درون",
    "uav",
    "drone",
    "alert",
}


@dataclass(frozen=True)
class ResolvedLocation:
    location_id: int
    name_ar: str
    name_en: str | None
    matched_alias_normalized: str
    raw_location_text: str
    confidence: float
    resolver_reason: str
    latitude: float
    longitude: float


class LocationResolver:
    def __init__(self, locations: list[LebanonLocation], aliases: list[LocationAlias]):
        self.locations = locations
        self.aliases = aliases
        self.alias_index: dict[str, list[tuple[LebanonLocation, LocationAlias]]] = {}
        by_id = {loc.id: loc for loc in locations}
        for alias in aliases:
            loc = by_id.get(alias.location_id)
            if loc and alias.alias_normalized:
                self.alias_index.setdefault(alias.alias_normalized, []).append((loc, alias))

    def resolve_candidates(
        self,
        text: str,
        min_confidence: int = 75,
        fuzzy_threshold: int = 94,
    ) -> list[ResolvedLocation]:
        normalized_text = normalize_location_name(text)
        found: dict[int, ResolvedLocation] = {}
        for alias_norm, candidates in self.alias_index.items():
            if self._is_bad_alias(alias_norm):
                continue
            match_confidence = self._match_confidence(alias_norm, normalized_text, fuzzy_threshold)
            if match_confidence <= 0:
                continue
            winner, alias, ambiguous = self._choose_candidate(candidates)
            confidence = round(match_confidence * float(alias.confidence_weight), 2)
            if confidence < min_confidence:
                continue
            if ambiguous and confidence < 96:
                continue
            raw = self._raw_window(text, alias_norm)
            result = ResolvedLocation(
                location_id=winner.id,
                name_ar=winner.primary_name_ar,
                name_en=winner.primary_name_en,
                matched_alias_normalized=alias_norm,
                raw_location_text=raw or alias_norm,
                confidence=confidence,
                resolver_reason=self._reason(match_confidence, alias, ambiguous),
                latitude=float(winner.latitude),
                longitude=float(winner.longitude),
            )
            previous = found.get(winner.id)
            if previous is None or result.confidence > previous.confidence:
                found[winner.id] = result
        return sorted(found.values(), key=lambda item: (-item.confidence, item.name_ar))

    def resolve_terms(
        self,
        terms: list[str],
        min_confidence: int = 75,
        fuzzy_threshold: int = 94,
    ) -> list[ResolvedLocation]:
        return self.resolve_candidates(" ".join(terms), min_confidence, fuzzy_threshold)

    @staticmethod
    def _is_bad_alias(alias_norm: str) -> bool:
        return len(alias_norm) < 3 or alias_norm in GENERIC_WORDS

    @staticmethod
    def _match_confidence(alias_norm: str, normalized_text: str, fuzzy_threshold: int) -> float:
        pattern = rf"(^|\s){re.escape(alias_norm)}(\s|$)"
        if re.search(pattern, normalized_text):
            return 100.0
        arabic_prefix_pattern = rf"(^|\s)[وف]{re.escape(alias_norm)}(\s|$)"
        if re.search(arabic_prefix_pattern, normalized_text):
            return 97.0
        if len(alias_norm) < 5:
            return 0.0
        effective_fuzzy_threshold = fuzzy_threshold
        compact_alias = alias_norm.replace(" ", "")
        if len(compact_alias) <= 6:
            effective_fuzzy_threshold = max(effective_fuzzy_threshold, 94)
        words = normalized_text.split()
        size = max(1, len(alias_norm.split()))
        best = 0.0
        for idx in range(max(1, len(words) - size + 1)):
            window = " ".join(words[idx : idx + size])
            if not LocationResolver._fuzzy_compatible(alias_norm, window):
                continue
            ratio = SequenceMatcher(None, alias_norm, window).ratio()
            best = max(best, ratio * 100)
        if best >= effective_fuzzy_threshold:
            return best
        return 0.0

    @staticmethod
    def _choose_candidate(
        candidates: list[tuple[LebanonLocation, LocationAlias]]
    ) -> tuple[LebanonLocation, LocationAlias, bool]:
        sorted_candidates = sorted(
            candidates,
            key=lambda item: (
                LocationResolver._alias_source_rank(item[1]),
                float(item[1].confidence_weight),
                item[0].priority_score,
            ),
            reverse=True,
        )
        if len(sorted_candidates) <= 1:
            return sorted_candidates[0][0], sorted_candidates[0][1], False
        top_loc, top_alias = sorted_candidates[0]
        second_loc, second_alias = sorted_candidates[1]
        ambiguous = (
            LocationResolver._alias_source_rank(top_alias) == LocationResolver._alias_source_rank(second_alias)
            and float(top_alias.confidence_weight) == float(second_alias.confidence_weight)
            and top_loc.priority_score == second_loc.priority_score
        )
        return top_loc, top_alias, ambiguous

    @staticmethod
    def _fuzzy_compatible(alias_norm: str, window: str) -> bool:
        alias_compact = LocationResolver._without_leading_al(alias_norm.replace(" ", ""))
        window_compact = LocationResolver._without_leading_al(window.replace(" ", ""))
        if not alias_compact or not window_compact:
            return False
        if alias_compact[0] != window_compact[0]:
            return False
        if abs(len(alias_compact) - len(window_compact)) > max(2, int(len(alias_compact) * 0.30)):
            return False
        if alias_compact[-1] != window_compact[-1]:
            return SequenceMatcher(None, alias_compact, window_compact).ratio() >= 0.94
        return True

    @staticmethod
    def _without_leading_al(value: str) -> str:
        return value[2:] if value.startswith("ال") and len(value) > 2 else value

    @staticmethod
    def _alias_source_rank(alias: LocationAlias) -> int:
        source = alias.source or ""
        ranks = {
            "txt_primary_ar": 100,
            "manual_common_alias": 96,
            "txt_exact_ar": 90,
            "txt_primary_en": 80,
            "txt_exact_en": 75,
            "txt_generated_al": 60,
            "txt_generated_context": 55,
            "txt_generated_prefix": 55,
        }
        return ranks.get(source, 70)

    @staticmethod
    def _reason(match_confidence: float, alias: LocationAlias, ambiguous: bool) -> str:
        if match_confidence >= 99:
            base = "exact_alias_match"
        else:
            base = "strict_fuzzy_alias_match"
        if alias.source:
            base = f"{base}:{alias.source}"
        if ambiguous:
            base = f"{base}:duplicate_alias_priority_tie"
        return base

    @staticmethod
    def _raw_window(text: str, alias_norm: str) -> str:
        for chunk in re.split(r"[\n،,;؛|]+", text or ""):
            if normalize_location_name(alias_norm) in normalize_location_name(chunk):
                return chunk.strip()[:255]
        return alias_norm[:255]

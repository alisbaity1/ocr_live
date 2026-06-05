from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

from app.db.models import LebanonLocation, LocationAlias
from app.locations.generic_tokens import is_generic_standalone_token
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
        self.token_alias_index: dict[str, set[str]] = {}
        self.resolution_cache: dict[tuple[str, int, int, bool], list[ResolvedLocation]] = {}
        by_id = {loc.id: loc for loc in locations}
        for alias in aliases:
            loc = by_id.get(alias.location_id)
            if loc and alias.alias_normalized:
                self.alias_index.setdefault(alias.alias_normalized, []).append((loc, alias))
                for token in alias.alias_normalized.split():
                    self.token_alias_index.setdefault(token, set()).add(alias.alias_normalized)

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
            winner, alias, ambiguous = self._choose_candidate(candidates, alias_norm)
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

    def resolve_phrase(
        self,
        text: str,
        min_confidence: int = 75,
        fuzzy_threshold: int = 94,
        allow_fuzzy: bool = True,
    ) -> list[ResolvedLocation]:
        normalized = normalize_location_name(text)
        cache_key = (normalized, int(min_confidence), int(fuzzy_threshold), bool(allow_fuzzy))
        if cache_key in self.resolution_cache:
            return self.resolution_cache[cache_key]
        if not normalized or self._is_bad_alias(normalized) or is_generic_standalone_token(normalized):
            self.resolution_cache[cache_key] = []
            return []
        found: dict[int, ResolvedLocation] = {}
        exact_candidates = self.alias_index.get(normalized, [])
        if exact_candidates:
            result = self._result_from_candidates(text, normalized, 100.0, exact_candidates, min_confidence)
            if result:
                found[result.location_id] = result
        if not found and allow_fuzzy:
            for alias_norm in self._shortlisted_aliases(normalized):
                if self._is_bad_alias(alias_norm) or is_generic_standalone_token(alias_norm):
                    continue
                match_confidence = self._phrase_match_confidence(alias_norm, normalized, fuzzy_threshold)
                if match_confidence <= 0:
                    continue
                result = self._result_from_candidates(
                    text,
                    alias_norm,
                    match_confidence,
                    self.alias_index.get(alias_norm, []),
                    min_confidence,
                )
                if result:
                    previous = found.get(result.location_id)
                    if previous is None or result.confidence > previous.confidence:
                        found[result.location_id] = result
        output = sorted(found.values(), key=lambda item: (-item.confidence, item.name_ar))
        self.resolution_cache[cache_key] = output
        return output

    def resolve_candidates_batch(
        self,
        candidates: list[str],
        min_confidence: int = 75,
        fuzzy_threshold: int = 90,
        allow_fuzzy: bool = True,
    ) -> dict[str, list[ResolvedLocation]]:
        output: dict[str, list[ResolvedLocation]] = {}
        seen: set[str] = set()
        for candidate in candidates:
            normalized = normalize_location_name(candidate)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            output[normalized] = self.resolve_phrase(
                candidate,
                min_confidence=min_confidence,
                fuzzy_threshold=fuzzy_threshold,
                allow_fuzzy=allow_fuzzy,
            )
        return output

    @staticmethod
    def _is_bad_alias(alias_norm: str) -> bool:
        return len(alias_norm) < 3 or alias_norm in GENERIC_WORDS

    def _shortlisted_aliases(self, normalized: str, limit: int = 100) -> list[str]:
        words = normalized.split()
        if not words:
            return []
        candidate_aliases: set[str] = set()
        first = words[0]
        candidate_aliases.update(self.token_alias_index.get(first, set()))
        compact = normalized.replace(" ", "")
        for token in words[1:]:
            candidate_aliases.update(self.token_alias_index.get(token, set()))
        filtered = [
            alias
            for alias in candidate_aliases
            if abs(len(alias.replace(" ", "")) - len(compact)) <= max(3, int(len(compact) * 0.35))
        ]
        return sorted(filtered, key=lambda alias: abs(len(alias) - len(normalized)))[:limit]

    @staticmethod
    def _phrase_match_confidence(alias_norm: str, normalized: str, fuzzy_threshold: int) -> float:
        if alias_norm == normalized:
            return 100.0
        if len(alias_norm) < 5 or len(normalized) < 5:
            return 0.0
        if not LocationResolver._fuzzy_compatible(alias_norm, normalized):
            return 0.0
        ratio = SequenceMatcher(None, alias_norm, normalized).ratio() * 100
        return ratio if ratio >= fuzzy_threshold else 0.0

    def _result_from_candidates(
        self,
        raw_text: str,
        alias_norm: str,
        match_confidence: float,
        candidates: list[tuple[LebanonLocation, LocationAlias]],
        min_confidence: int,
    ) -> ResolvedLocation | None:
        if not candidates:
            return None
        winner, alias, ambiguous = self._choose_candidate(candidates, alias_norm)
        confidence = round(match_confidence * float(alias.confidence_weight), 2)
        if confidence < min_confidence:
            return None
        if ambiguous and confidence < 96:
            return None
        return ResolvedLocation(
            location_id=winner.id,
            name_ar=winner.primary_name_ar,
            name_en=winner.primary_name_en,
            matched_alias_normalized=alias_norm,
            raw_location_text=raw_text[:255],
            confidence=confidence,
            resolver_reason=self._reason(match_confidence, alias, ambiguous),
            latitude=float(winner.latitude),
            longitude=float(winner.longitude),
        )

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
        candidates: list[tuple[LebanonLocation, LocationAlias]],
        alias_norm: str = "",
    ) -> tuple[LebanonLocation, LocationAlias, bool]:
        sorted_candidates = sorted(
            candidates,
            key=lambda item: (
                LocationResolver._alias_source_rank(item[1]),
                float(item[1].confidence_weight),
                LocationResolver._primary_name_match_score(item[0], alias_norm),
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
            and LocationResolver._primary_name_match_score(top_loc, alias_norm)
            == LocationResolver._primary_name_match_score(second_loc, alias_norm)
            and top_loc.priority_score == second_loc.priority_score
        )
        return top_loc, top_alias, ambiguous

    @staticmethod
    def _primary_name_match_score(location: LebanonLocation, alias_norm: str) -> float:
        alias_norm = normalize_location_name(alias_norm)
        if not alias_norm:
            return 0.0
        names = [
            normalize_location_name(location.primary_name_ar),
            normalize_location_name(location.primary_name_en),
        ]
        compact_alias = alias_norm.replace(" ", "")
        best = 0.0
        for name in names:
            if not name:
                continue
            compact_name = name.replace(" ", "")
            if name == alias_norm or compact_name == compact_alias:
                best = max(best, 100.0)
                continue
            if alias_norm in name or name in alias_norm:
                best = max(best, 94.0)
            best = max(best, SequenceMatcher(None, compact_name, compact_alias).ratio() * 100)
        return round(best, 2)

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

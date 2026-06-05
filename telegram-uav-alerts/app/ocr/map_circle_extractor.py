from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import logging
import re
import time

import cv2
import numpy as np

from app.config import Settings
from app.locations.generic_tokens import is_generic_standalone_token, suppress_generic_standalone_locations
from app.locations.normalizer import normalize_location_name
from app.locations.resolver import LocationResolver, ResolvedLocation
from app.ocr.circle_detector import AlertCircle, detect_alert_circles
from app.ocr.map_label_ocr import MapOcrLabel, extract_map_labels

logger = logging.getLogger(__name__)


GENERIC_LABELS = {
    "كفر",
    "عين",
    "برج",
    "عرب",
    "دير",
    "طريق",
    "شارع",
    "مفرق",
    "حي",
    "مزرعة",
    "الحي",
    "sea",
    "road",
    "highway",
    "street",
    "route",
}

ROAD_TERMS = {
    "طريق",
    "شارع",
    "اتوستراد",
    "أوتوستراد",
    "مفرق",
    "highway",
    "road",
    "sea road",
    "street",
    "route",
}


@dataclass(frozen=True)
class CircleCandidate:
    circle_id: int
    label_text: str
    label_bbox: tuple[int, int, int, int]
    location: ResolvedLocation
    score: float
    ocr_confidence: float
    resolver_confidence: float
    distance_ratio: float
    bbox_inside_ratio: float
    reason: str


@dataclass(frozen=True)
class SelectedMapLocation:
    circle_id: int
    location: ResolvedLocation
    score: float
    label_text: str


@dataclass(frozen=True)
class MapCircleExtractionResult:
    image_mode: str
    circle_count: int
    resolved_locations: list[SelectedMapLocation]
    unresolved_circles: list[int]
    ambiguous_circles: list[int]
    raw_ocr_labels: list[MapOcrLabel]
    selected_candidates: list[CircleCandidate]
    rejected_candidates: list[dict]
    overall_confidence: float
    shadow_mode: bool
    notes: str
    timings: dict[str, int] | None = None


class MapCircleExtractor:
    def __init__(self, settings: Settings, resolver: LocationResolver):
        self.settings = settings
        self.resolver = resolver

    def run(
        self,
        image_path: str | Path,
        debug_source: str = "image",
        force_debug: bool = False,
        circles: list[AlertCircle] | None = None,
    ) -> MapCircleExtractionResult:
        started = time.monotonic()
        deadline = started + max(5, self.settings.map_circle_process_timeout_seconds)
        timings: dict[str, int] = {}
        image = cv2.imread(str(image_path))
        if image is None:
            return MapCircleExtractionResult(
                image_mode="map_circle",
                circle_count=0,
                resolved_locations=[],
                unresolved_circles=[],
                ambiguous_circles=[],
                raw_ocr_labels=[],
                selected_candidates=[],
                rejected_candidates=[],
                overall_confidence=0.0,
                shadow_mode=self.settings.map_circle_shadow_mode,
                notes="image_load_failed",
                timings={},
            )
        debug_dir = self._debug_dir(debug_source) if self._save_debug(force_debug) else None
        step = time.monotonic()
        circles = circles or detect_alert_circles(image, debug_dir=debug_dir)
        timings["circle_detection_ms"] = self._elapsed_ms(step)
        step = time.monotonic()
        labels = extract_map_labels(image_path, self.settings, circles=circles, debug_dir=debug_dir)
        timings["map_ocr_ms"] = self._elapsed_ms(step)
        if self._timed_out(deadline):
            return self._timeout_result(circles, labels, [], [], debug_dir, timings)
        step = time.monotonic()
        labels_by_circle = {
            circle.circle_id: [
                label for label in labels
                if self._geometry_score(circle, label)["distance_ratio"] <= self.settings.map_circle_expansion_ratio
            ]
            for circle in circles
        }
        candidate_texts = [
            label.raw_text
            for circle_labels in labels_by_circle.values()
            for label in circle_labels
            if not self._is_rejected_label(label)
        ]
        resolved_by_norm = self.resolver.resolve_candidates_batch(
            candidate_texts,
            min_confidence=self.settings.min_location_confidence,
            fuzzy_threshold=90,
            allow_fuzzy=True,
        )
        timings["resolution_ms"] = self._elapsed_ms(step)
        selected: list[SelectedMapLocation] = []
        selected_candidates: list[CircleCandidate] = []
        rejected: list[dict] = []
        unresolved: list[int] = []
        ambiguous: list[int] = []

        step = time.monotonic()
        for circle in circles:
            if self._timed_out(deadline):
                unresolved.extend([item.circle_id for item in circles if item.circle_id not in unresolved])
                break
            candidates = self._score_circle(circle, labels_by_circle.get(circle.circle_id, []), resolved_by_norm, rejected)
            viable = [candidate for candidate in candidates if candidate.score >= self.settings.map_circle_min_location_score]
            if not viable:
                unresolved.append(circle.circle_id)
                continue
            viable.sort(key=lambda item: item.score, reverse=True)
            best = viable[0]
            if (
                len(viable) > 1
                and viable[1].location.location_id != best.location.location_id
                and best.score - viable[1].score < self.settings.map_circle_min_score_gap
                and self._geometry_competes_with_best(best, viable[1])
            ):
                ambiguous.append(circle.circle_id)
                continue
            selected_candidates.append(best)
            selected.append(
                SelectedMapLocation(
                    circle_id=circle.circle_id,
                    location=best.location,
                    score=best.score,
                    label_text=best.label_text,
                )
            )
        near_circle_selected, near_circle_candidates = self._select_near_circle_locations(
            {circle.circle_id: circle for circle in circles},
            labels_by_circle,
            selected,
        )
        selected.extend(near_circle_selected)
        selected_candidates.extend(near_circle_candidates)
        footer_selected, footer_candidates = self._select_footer_locations(labels, selected)
        selected.extend(footer_selected)
        selected_candidates.extend(footer_candidates)
        timings["scoring_ms"] = self._elapsed_ms(step)

        deduped = self._dedupe_selected(selected)
        overall = sum(item.score for item in deduped) / len(deduped) if deduped else 0.0
        result = MapCircleExtractionResult(
            image_mode="map_circle",
            circle_count=len(circles),
            resolved_locations=deduped,
            unresolved_circles=unresolved,
            ambiguous_circles=ambiguous,
            raw_ocr_labels=labels,
            selected_candidates=selected_candidates,
            rejected_candidates=rejected[:250],
            overall_confidence=round(overall, 3),
            shadow_mode=self.settings.map_circle_shadow_mode,
            notes="map_circle_shadow_mode" if self.settings.map_circle_shadow_mode else "map_circle_active",
            timings={**timings, "total_ms": self._elapsed_ms(started)},
        )
        self._write_debug_result(result, debug_dir)
        self._write_debug_overlay(image, circles, result, debug_dir)
        logger.info(
            "map-circle extraction complete",
            extra={
                "_circle_count": len(circles),
                "_resolved_locations": [item.location.name_ar for item in deduped],
                "_unresolved_circles": unresolved,
                "_ambiguous_circles": ambiguous,
                "_shadow_mode": self.settings.map_circle_shadow_mode,
                "_overall_confidence": result.overall_confidence,
                "_elapsed_ms": result.timings.get("total_ms") if result.timings else None,
            },
        )
        return result

    def _score_circle(
        self,
        circle: AlertCircle,
        labels: list[MapOcrLabel],
        resolved_by_norm: dict[str, list[ResolvedLocation]],
        rejected: list[dict],
    ) -> list[CircleCandidate]:
        candidates: list[CircleCandidate] = []
        for label in labels:
            geometry = self._geometry_score(circle, label)
            if geometry["distance_ratio"] > self.settings.map_circle_expansion_ratio:
                rejected.append(self._reject(label, circle, "outside_circle_geometry", geometry))
                continue
            if self._is_rejected_label(label):
                rejected.append(self._reject(label, circle, "generic_or_road_label", geometry))
                continue
            resolved = resolved_by_norm.get(label.normalized_text, [])
            if not resolved:
                resolved = self._resolve_exact_aliases_in_label(label)
            if not resolved:
                rejected.append(self._reject(label, circle, "no_db_alias_match", geometry))
                continue
            for location in resolved[:2]:
                if is_generic_standalone_token(location.matched_alias_normalized) or is_generic_standalone_token(location.name_ar):
                    rejected.append(self._reject(label, circle, "generic_standalone_location", geometry))
                    continue
                if self._is_weak_generated_alias_match(label, location):
                    rejected.append(self._reject(label, circle, "weak_generated_alias_match", geometry))
                    continue
                exact_alias = "exact_alias_match" in location.resolver_reason
                if geometry["bbox_inside_ratio"] < 0.05 and not exact_alias:
                    rejected.append(self._reject(label, circle, "outside_circle_geometry", geometry))
                    continue
                resolver_score = location.confidence / 100.0
                ocr_score = label.ocr_confidence / 100.0
                if exact_alias:
                    ocr_score = max(ocr_score, 0.45)
                center_score = self._center_proximity_score(geometry["distance_ratio"])
                score = (
                    resolver_score * 0.35
                    + ocr_score * 0.20
                    + center_score * 0.15
                    + geometry["bbox_inside_ratio"] * 0.25
                )
                if exact_alias:
                    score += 0.08
                if geometry["distance_ratio"] > 1.0:
                    score -= 0.08
                if (
                    exact_alias
                    and geometry["distance_ratio"] <= 1.05
                    and geometry["bbox_inside_ratio"] >= 0.25
                ):
                    score = max(score, 0.86)
                elif exact_alias and label.ocr_confidence >= 42 and geometry["distance_ratio"] <= self.settings.map_circle_expansion_ratio:
                    score = max(score, 0.86)
                score = min(1.0, score)
                candidate = CircleCandidate(
                    circle_id=circle.circle_id,
                    label_text=label.raw_text,
                    label_bbox=label.bbox,
                    location=location,
                    score=round(score, 3),
                    ocr_confidence=round(label.ocr_confidence, 2),
                    resolver_confidence=round(location.confidence, 2),
                    distance_ratio=round(geometry["distance_ratio"], 3),
                    bbox_inside_ratio=round(geometry["bbox_inside_ratio"], 3),
                    reason=location.resolver_reason,
                )
                candidates.append(candidate)
                if candidate.score < self.settings.map_circle_min_location_score:
                    rejected.append(self._reject(label, circle, "below_score_threshold", geometry, candidate))
        return candidates

    def _select_near_circle_locations(
        self,
        circles_by_id: dict[int, AlertCircle],
        labels_by_circle: dict[int, list[MapOcrLabel]],
        selected: list[SelectedMapLocation],
    ) -> tuple[list[SelectedMapLocation], list[CircleCandidate]]:
        selected_ids = {item.location.location_id for item in selected}
        selected_circle_ids = {item.circle_id for item in selected if item.circle_id > 0}
        best_by_location: dict[int, tuple[SelectedMapLocation, CircleCandidate]] = {}
        for circle_id, labels in labels_by_circle.items():
            circle = circles_by_id.get(circle_id)
            if circle is None:
                continue
            for label in labels:
                if self._is_footer_label(label) or self._is_rejected_label(label) or label.ocr_confidence < 35:
                    continue
                geometry = self._geometry_score(circle, label)
                if geometry["distance_ratio"] > self.settings.map_circle_expansion_ratio:
                    continue
                resolved_locations = self._resolve_exact_aliases_in_label(label)
                for location in resolved_locations[:3]:
                    if location.location_id in selected_ids:
                        continue
                    if is_generic_standalone_token(location.matched_alias_normalized) or is_generic_standalone_token(location.name_ar):
                        continue
                    if self._is_weak_generated_alias_match(label, location):
                        continue
                    if self._is_short_english_fragment(location):
                        continue
                    exact_alias = "exact_alias_match" in location.resolver_reason
                    if not exact_alias and location.confidence < 98:
                        continue
                    if (
                        circle_id in selected_circle_ids
                        and geometry["bbox_inside_ratio"] < 0.05
                        and geometry["distance_ratio"] > 1.05
                    ):
                        continue
                    score = self._near_circle_location_score(label, location, geometry, exact_alias)
                    if score < self.settings.map_circle_min_location_score:
                        continue
                    selected_item = SelectedMapLocation(
                        circle_id=circle_id,
                        location=location,
                        score=score,
                        label_text=label.raw_text,
                    )
                    candidate = CircleCandidate(
                        circle_id=circle_id,
                        label_text=label.raw_text,
                        label_bbox=label.bbox,
                        location=location,
                        score=score,
                        ocr_confidence=round(label.ocr_confidence, 2),
                        resolver_confidence=round(location.confidence, 2),
                        distance_ratio=round(geometry["distance_ratio"], 3),
                        bbox_inside_ratio=round(geometry["bbox_inside_ratio"], 3),
                        reason=f"near_circle_label:{location.resolver_reason}",
                    )
                    previous = best_by_location.get(location.location_id)
                    if previous is None or score > previous[0].score:
                        best_by_location[location.location_id] = (selected_item, candidate)
        output = [item for item, _ in best_by_location.values()]
        candidates = [candidate for _, candidate in best_by_location.values()]
        return output, candidates

    def _resolve_exact_aliases_in_label(self, label: MapOcrLabel) -> list[ResolvedLocation]:
        normalized = label.normalized_text
        if not normalized:
            return []
        aliases: set[str] = set()
        if normalized in self.resolver.alias_index:
            aliases.add(normalized)
        for token in normalized.split():
            for alias_norm in self.resolver.token_alias_index.get(token, set()):
                if self._alias_in_label(alias_norm, normalized):
                    aliases.add(alias_norm)
        output: dict[int, ResolvedLocation] = {}
        for alias_norm in sorted(aliases, key=lambda item: (-len(item), item)):
            resolved = self.resolver.resolve_phrase(
                alias_norm,
                min_confidence=self.settings.min_location_confidence,
                fuzzy_threshold=100,
                allow_fuzzy=False,
            )
            for location in resolved:
                previous = output.get(location.location_id)
                if previous is None or location.confidence > previous.confidence:
                    output[location.location_id] = location
        return sorted(output.values(), key=lambda item: (-item.confidence, item.name_ar))

    @staticmethod
    def _alias_in_label(alias_norm: str, normalized_label: str) -> bool:
        if alias_norm == normalized_label:
            return True
        pattern = rf"(^|\s){re.escape(alias_norm)}(\s|$)"
        return bool(re.search(pattern, normalized_label))

    @staticmethod
    def _is_weak_generated_alias_match(label: MapOcrLabel, location: ResolvedLocation) -> bool:
        if "txt_generated_al" not in location.resolver_reason:
            return False
        alias_norm = location.matched_alias_normalized
        if alias_norm == label.normalized_text:
            return False
        return len(alias_norm.split()) == 1 or len(alias_norm.replace(" ", "")) < 5

    @staticmethod
    def _is_short_english_fragment(location: ResolvedLocation) -> bool:
        alias_norm = location.matched_alias_normalized
        if not alias_norm.isascii():
            return False
        return len(alias_norm.replace(" ", "")) <= 3

    def _select_footer_locations(
        self,
        labels: list[MapOcrLabel],
        selected: list[SelectedMapLocation],
    ) -> tuple[list[SelectedMapLocation], list[CircleCandidate]]:
        selected_ids = {item.location.location_id for item in selected}
        output: list[SelectedMapLocation] = []
        candidates: list[CircleCandidate] = []
        for label in labels:
            if not self._is_footer_label(label) or self._is_rejected_label(label):
                continue
            resolved_locations = self.resolver.resolve_candidates(
                label.raw_text,
                min_confidence=self.settings.min_location_confidence,
                fuzzy_threshold=90,
            )
            for location in resolved_locations:
                if location.location_id in selected_ids:
                    continue
                if is_generic_standalone_token(location.matched_alias_normalized) or is_generic_standalone_token(location.name_ar):
                    continue
                score = self._footer_location_score(label, location)
                if score < self.settings.map_circle_min_location_score:
                    continue
                selected_ids.add(location.location_id)
                selected_item = SelectedMapLocation(
                    circle_id=0,
                    location=location,
                    score=score,
                    label_text=label.raw_text,
                )
                output.append(selected_item)
                candidates.append(
                    CircleCandidate(
                        circle_id=0,
                        label_text=label.raw_text,
                        label_bbox=label.bbox,
                        location=location,
                        score=score,
                        ocr_confidence=round(label.ocr_confidence, 2),
                        resolver_confidence=round(location.confidence, 2),
                        distance_ratio=0.0,
                        bbox_inside_ratio=1.0,
                        reason=f"footer_label:{location.resolver_reason}",
                    )
                )
        return output, candidates

    @staticmethod
    def _is_footer_label(label: MapOcrLabel) -> bool:
        return "frame_footer" in label.engine

    @staticmethod
    def _footer_location_score(label: MapOcrLabel, location: ResolvedLocation) -> float:
        resolver_score = location.confidence / 100.0
        ocr_score = max(label.ocr_confidence / 100.0, 0.55)
        score = (resolver_score * 0.68) + (ocr_score * 0.22) + 0.10
        if "exact_alias_match" in location.resolver_reason:
            score = max(score, 0.90)
        return round(min(1.0, score), 3)

    @staticmethod
    def _near_circle_location_score(
        label: MapOcrLabel,
        location: ResolvedLocation,
        geometry: dict[str, float],
        exact_alias: bool,
    ) -> float:
        resolver_score = location.confidence / 100.0
        ocr_score = max(label.ocr_confidence / 100.0, 0.45 if exact_alias else 0.0)
        center_score = MapCircleExtractor._center_proximity_score(geometry["distance_ratio"])
        score = (
            resolver_score * 0.56
            + ocr_score * 0.20
            + center_score * 0.12
            + geometry["bbox_inside_ratio"] * 0.07
        )
        if exact_alias:
            score += 0.05
            score = max(score, 0.86)
        if geometry["bbox_inside_ratio"] < 0.05 and geometry["distance_ratio"] > 1.15:
            score -= 0.02
        return round(min(1.0, score), 3)

    @staticmethod
    def _geometry_competes_with_best(best: CircleCandidate, challenger: CircleCandidate) -> bool:
        return (
            challenger.bbox_inside_ratio >= best.bbox_inside_ratio - 0.15
            and challenger.distance_ratio <= best.distance_ratio + 0.15
        )

    @staticmethod
    def _geometry_score(circle: AlertCircle, label: MapOcrLabel) -> dict[str, float]:
        distance = float(np.hypot(label.center_x - circle.center_x, label.center_y - circle.center_y))
        distance_ratio = distance / max(circle.radius, 1.0)
        x1, y1, x2, y2 = label.bbox
        samples_inside = 0
        samples_total = 0
        for x in np.linspace(x1, x2, 5):
            for y in np.linspace(y1, y2, 3):
                samples_total += 1
                if float(np.hypot(x - circle.center_x, y - circle.center_y)) <= circle.radius * 1.04:
                    samples_inside += 1
        return {
            "distance_ratio": distance_ratio,
            "bbox_inside_ratio": samples_inside / max(samples_total, 1),
        }

    @staticmethod
    def _center_proximity_score(distance_ratio: float) -> float:
        if distance_ratio <= 0.45:
            return 1.0
        if distance_ratio >= 1.30:
            return 0.0
        return max(0.0, (1.30 - distance_ratio) / 0.85)

    @staticmethod
    def _is_rejected_label(label: MapOcrLabel) -> bool:
        normalized = normalize_location_name(label.raw_text)
        tokens = normalized.split()
        if normalized in GENERIC_LABELS:
            return True
        if len(tokens) == 1 and tokens[0] in GENERIC_LABELS:
            return True
        if is_generic_standalone_token(normalized):
            return True
        return any(term in normalized for term in ROAD_TERMS)

    @staticmethod
    def _allow_fuzzy(label: MapOcrLabel) -> bool:
        normalized = normalize_location_name(label.raw_text)
        if len(normalized) < 5 or len(normalized) > 36:
            return False
        if re.search(r"\d", normalized):
            return False
        return len(normalized.split()) <= 4

    @staticmethod
    def _dedupe_selected(selected: list[SelectedMapLocation]) -> list[SelectedMapLocation]:
        by_location: dict[int, SelectedMapLocation] = {}
        for item in selected:
            previous = by_location.get(item.location.location_id)
            if previous is None or item.score > previous.score:
                by_location[item.location.location_id] = item
        allowed_locations = {
            location.location_id
            for location in suppress_generic_standalone_locations([item.location for item in by_location.values()])
        }
        return sorted(
            [item for item in by_location.values() if item.location.location_id in allowed_locations],
            key=lambda item: (-item.score, item.location.name_ar),
        )

    @staticmethod
    def _reject(
        label: MapOcrLabel,
        circle: AlertCircle,
        reason: str,
        geometry: dict[str, float],
        candidate: CircleCandidate | None = None,
    ) -> dict:
        payload = {
            "circle_id": circle.circle_id,
            "label_text": label.raw_text,
            "bbox": label.bbox,
            "ocr_confidence": round(label.ocr_confidence, 2),
            "reason": reason,
            "distance_ratio": round(geometry["distance_ratio"], 3),
            "bbox_inside_ratio": round(geometry["bbox_inside_ratio"], 3),
        }
        if candidate:
            payload["score"] = candidate.score
            payload["location_id"] = candidate.location.location_id
            payload["location_name_ar"] = candidate.location.name_ar
        return payload

    def _save_debug(self, force_debug: bool) -> bool:
        return force_debug or self.settings.debug_location_pipeline or self.settings.map_circle_save_debug

    @staticmethod
    def _debug_dir(debug_source: str) -> Path:
        safe = debug_source.replace("@", "").replace(":", "_").replace("/", "_").replace("\\", "_")
        return Path("runtime") / "debug" / "map_circle" / safe

    @staticmethod
    def _write_debug_result(result: MapCircleExtractionResult, debug_dir: Path | None) -> None:
        if not debug_dir:
            return
        try:
            debug_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "image_mode": result.image_mode,
                "circle_count": result.circle_count,
                "resolved_locations": [
                    {
                        "circle_id": item.circle_id,
                        "location_id": item.location.location_id,
                        "official_name_ar": item.location.name_ar,
                        "score": item.score,
                        "label_text": item.label_text,
                    }
                    for item in result.resolved_locations
                ],
                "unresolved_circles": result.unresolved_circles,
                "ambiguous_circles": result.ambiguous_circles,
                "raw_ocr_labels": [asdict(label) for label in result.raw_ocr_labels],
                "selected_candidates": [
                    {
                        **asdict(candidate),
                        "location": {
                            "location_id": candidate.location.location_id,
                            "name_ar": candidate.location.name_ar,
                            "name_en": candidate.location.name_en,
                        },
                    }
                    for candidate in result.selected_candidates
                ],
                "rejected_candidates": result.rejected_candidates,
                "overall_confidence": result.overall_confidence,
                "shadow_mode": result.shadow_mode,
                "notes": result.notes,
                "timings": result.timings or {},
            }
            (debug_dir / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            (debug_dir / "timings.json").write_text(json.dumps(result.timings or {}, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _write_debug_overlay(
        image,
        circles: list[AlertCircle],
        result: MapCircleExtractionResult,
        debug_dir: Path | None,
    ) -> None:
        if not debug_dir:
            return
        try:
            selected_by_circle = {item.circle_id: item for item in result.resolved_locations}
            overlay = image.copy()
            for circle in circles:
                selected = selected_by_circle.get(circle.circle_id)
                color = (0, 180, 0) if selected else (0, 0, 255)
                center = (int(round(circle.center_x)), int(round(circle.center_y)))
                cv2.circle(overlay, center, int(round(circle.radius)), color, 3)
                label = str(circle.circle_id)
                if selected:
                    label = f"{circle.circle_id}:{selected.location.name_ar}"
                cv2.putText(overlay, label, center, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            cv2.imwrite(str(debug_dir / "selected_candidates.jpg"), overlay)
        except Exception:
            pass

    @staticmethod
    def _elapsed_ms(start: float) -> int:
        return int((time.monotonic() - start) * 1000)

    @staticmethod
    def _timed_out(deadline: float) -> bool:
        return time.monotonic() >= deadline

    def _timeout_result(
        self,
        circles: list[AlertCircle],
        labels: list[MapOcrLabel],
        selected_candidates: list[CircleCandidate],
        rejected: list[dict],
        debug_dir: Path | None,
        timings: dict[str, int],
    ) -> MapCircleExtractionResult:
        result = MapCircleExtractionResult(
            image_mode="map_circle",
            circle_count=len(circles),
            resolved_locations=[],
            unresolved_circles=[circle.circle_id for circle in circles],
            ambiguous_circles=[],
            raw_ocr_labels=labels,
            selected_candidates=selected_candidates,
            rejected_candidates=rejected[:250],
            overall_confidence=0.0,
            shadow_mode=self.settings.map_circle_shadow_mode,
            notes="map_circle_timeout",
            timings={**timings, "total_ms": sum(timings.values())},
        )
        self._write_debug_result(result, debug_dir)
        logger.warning(
            "map-circle extraction timed out",
            extra={"_circle_count": len(circles), "_elapsed_ms": result.timings.get("total_ms")},
        )
        return result

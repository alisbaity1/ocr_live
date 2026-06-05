from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path

from sqlalchemy.orm import sessionmaker, Session

from app.ai.classifier import AlertClassifier, ClassificationResult
from app.ai.location_extractor import LocationExtractor
from app.config import Settings
from app.db.repository import Repository
from app.locations.generic_tokens import suppress_generic_standalone_locations
from app.locations.resolver import LocationResolver, ResolvedLocation
from app.ocr.map_circle_extractor import MapCircleExtractionResult, MapCircleExtractor
from app.ocr.ocr_pipeline import OcrPipeline, OcrPipelineResult
from app.publisher.formatter import format_alert
from app.publisher.telegram_publisher import TelegramPublisher
from app.utils.dedupe import message_hash

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IncomingMessage:
    source_channel: str
    telegram_message_id: int
    telegram_date: datetime | None
    text: str
    image_path: str | None = None


@dataclass(frozen=True)
class ProcessResult:
    status: str
    reason: str
    classification: ClassificationResult
    locations: list[ResolvedLocation]
    published_text: str | None = None


class AlertProcessor:
    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker[Session],
        publisher: TelegramPublisher | None = None,
    ):
        self.settings = settings
        self.session_factory = session_factory
        self.publisher = publisher
        self.classifier = AlertClassifier()
        self.ocr = OcrPipeline(settings)

    async def process(self, incoming: IncomingMessage) -> ProcessResult:
        ocr_result = OcrPipelineResult("", 0.0, "none", "no_image")
        if incoming.image_path:
            try:
                ocr_result = self.ocr.run(incoming.image_path)
            except Exception as exc:
                logger.exception("ocr pipeline failed", extra={"_error": str(exc)})
                ocr_result = OcrPipelineResult("", 0.0, "error", str(exc))
        merged_text = "\n".join(part for part in [incoming.text, ocr_result.text] if part)
        classification = self.classifier.classify(merged_text)
        msg_hash = message_hash(incoming.text, ocr_result.text, incoming.image_path)
        is_map_circle_image = bool(incoming.image_path) and "image_mode=map_circle" in ocr_result.notes

        session = self.session_factory()
        try:
            repo = Repository(session)
            message, _ = repo.get_or_create_message(
                source_channel=incoming.source_channel,
                telegram_message_id=incoming.telegram_message_id,
                telegram_date=incoming.telegram_date,
                raw_text=incoming.text,
                has_image=bool(incoming.image_path),
                image_path=incoming.image_path,
                msg_hash=msg_hash,
            )
            repo.add_ocr_result(
                message.id,
                ocr_result.engine,
                ocr_result.text,
                ocr_result.confidence,
                ocr_result.notes,
            )
            resolver: LocationResolver | None = None
            map_circle_result: MapCircleExtractionResult | None = None
            map_circle_locations: list[ResolvedLocation] = []
            if is_map_circle_image and self.settings.map_circle_enabled:
                resolver = LocationResolver(repo.load_enabled_locations(), repo.load_aliases())
                map_circle_result = MapCircleExtractor(self.settings, resolver).run(
                    incoming.image_path,
                    debug_source=f"{incoming.source_channel}:{incoming.telegram_message_id}",
                )
                map_circle_locations = [
                    item.location
                    for item in map_circle_result.resolved_locations
                    if item.score >= self.settings.map_circle_min_location_score
                ]
                repo.add_ocr_result(
                    message.id,
                    "map_circle",
                    "\n".join(label.raw_text for label in map_circle_result.raw_ocr_labels),
                    map_circle_result.overall_confidence * 100,
                    (
                        f"image_mode=map_circle; circle_count={map_circle_result.circle_count}; "
                        f"resolved={len(map_circle_locations)}; unresolved={map_circle_result.unresolved_circles}; "
                        f"ambiguous={map_circle_result.ambiguous_circles}; shadow_mode={map_circle_result.shadow_mode}"
                    ),
                )
            should_resolve_image = (
                bool(incoming.image_path)
                and (
                    "bottom_strip_candidate_only" in ocr_result.notes
                    or "bottom_strip_high_confidence_only" in ocr_result.notes
                    or "bottom_strip_candidate_collected" in ocr_result.notes
                )
                and len(ocr_result.text or "") <= 5000
            )
            if classification.alert_type != "not_relevant" or should_resolve_image:
                resolver = resolver or LocationResolver(repo.load_enabled_locations(), repo.load_aliases())
                extractor = LocationExtractor(
                    resolver,
                    self.settings.min_location_confidence,
                    fuzzy_threshold=88 if incoming.image_path else 94,
                    debug=self.settings.debug_location_pipeline,
                    debug_source=f"{incoming.source_channel}:{incoming.telegram_message_id}",
                )
                locations = extractor.extract(merged_text)
            else:
                locations = []
            if should_resolve_image and classification.alert_type == "not_relevant" and locations:
                classification = ClassificationResult(
                    alert_type="uav",
                    is_valid_alert=True,
                    confidence=max(80.0, ocr_result.confidence),
                    reason="red_alert_image_with_confirmed_locations",
                    summary=classification.summary or "Red Alert image with confirmed DB locations",
                )
            if (
                map_circle_result
                and map_circle_locations
                and not self.settings.map_circle_shadow_mode
                and self.settings.map_circle_allow_partial_publish
            ):
                locations = self._merge_locations(locations, map_circle_locations)
                if classification.alert_type == "not_relevant":
                    classification = ClassificationResult(
                        alert_type="uav",
                        is_valid_alert=True,
                        confidence=max(80.0, map_circle_result.overall_confidence * 100),
                        reason="map_circle_image_with_confirmed_locations",
                        summary=classification.summary or "Map-circle alert image with confirmed DB locations",
                    )
            elif map_circle_result and map_circle_locations:
                logger.info(
                    "map-circle result kept in shadow mode",
                    extra={
                        "_source": incoming.source_channel,
                        "_telegram_message_id": incoming.telegram_message_id,
                        "_locations": [loc.name_ar for loc in map_circle_locations],
                        "_shadow_mode": self.settings.map_circle_shadow_mode,
                    },
                )
            classified = repo.add_classification(
                message.id,
                classification.alert_type,
                classification.is_valid_alert,
                classification.confidence,
                classification.reason,
                classification.summary,
            )
            repo.add_alert_locations(
                classified.id,
                [
                    {
                        "location_id": loc.location_id,
                        "raw_location_text": loc.raw_location_text,
                        "confidence": loc.confidence,
                        "resolver_reason": loc.resolver_reason,
                        "latitude": loc.latitude,
                        "longitude": loc.longitude,
                    }
                    for loc in locations
                ],
            )
            result = await self._publish_if_allowed(repo, classified.id, incoming, classification, locations)
            session.commit()
            logger.info(
                "message processed",
                extra={
                    "_source": incoming.source_channel,
                    "_telegram_message_id": incoming.telegram_message_id,
                    "_status": result.status,
                    "_reason": result.reason,
                    "_locations": [loc.name_ar for loc in locations],
                    "_confidence": classification.confidence,
                },
            )
            return result
        except Exception:
            session.rollback()
            logger.exception("processing failed")
            return ProcessResult("failed", "processing_exception", classification, [])
        finally:
            session.close()

    async def _publish_if_allowed(
        self,
        repo: Repository,
        classified_id: int,
        incoming: IncomingMessage,
        classification: ClassificationResult,
        locations: list[ResolvedLocation],
    ) -> ProcessResult:
        if not classification.is_valid_alert or classification.confidence < self.settings.min_alert_confidence:
            repo.add_publish_status(classified_id, self.settings.telegram_destination_channel, None, "skipped", error=classification.reason)
            return ProcessResult("skipped", classification.reason, classification, locations)
        publishable_locations = [
            loc for loc in locations if loc.confidence >= self.settings.min_location_confidence
        ]
        if not publishable_locations and not self.settings.allow_no_location_alerts:
            repo.add_publish_status(classified_id, self.settings.telegram_destination_channel, None, "skipped", error="no_confident_location")
            return ProcessResult("skipped", "no_confident_location", classification, locations)
        text = format_alert(
            publishable_locations,
            incoming.source_channel,
            incoming.telegram_date,
            no_location=not publishable_locations,
        )
        if self.settings.debug_location_pipeline:
            self._write_publish_debug(incoming, publishable_locations, text)
        if repo.recently_published_duplicate(
            self.settings.telegram_destination_channel,
            text,
            self.settings.duplicate_window_minutes,
        ):
            repo.add_publish_status(classified_id, self.settings.telegram_destination_channel, text, "skipped", error="duplicate_recent_alert")
            return ProcessResult("skipped", "duplicate_recent_alert", classification, publishable_locations, text)
        if not self.publisher:
            repo.add_publish_status(classified_id, self.settings.telegram_destination_channel, text, "skipped", error="publisher_not_configured")
            return ProcessResult("skipped", "publisher_not_configured", classification, publishable_locations, text)
        try:
            published_id = await self.publisher.publish(text)
            repo.add_publish_status(
                classified_id,
                self.settings.telegram_destination_channel,
                text,
                "published",
                message_id=published_id,
            )
            return ProcessResult("published", "published", classification, publishable_locations, text)
        except Exception as exc:
            logger.exception("publish failed", extra={"_error": str(exc)})
            repo.add_publish_status(classified_id, self.settings.telegram_destination_channel, text, "failed", error=str(exc))
            return ProcessResult("failed", "publish_failed", classification, publishable_locations, text)

    @staticmethod
    def _write_publish_debug(incoming: IncomingMessage, locations: list[ResolvedLocation], text: str) -> None:
        import json

        try:
            debug_dir = Path("runtime") / "debug" / "pipeline"
            debug_dir.mkdir(parents=True, exist_ok=True)
            safe_source = incoming.source_channel.replace("@", "").replace("/", "_")
            path = debug_dir / f"{safe_source}_{incoming.telegram_message_id}_publish.json"
            payload = {
                "source": incoming.source_channel,
                "telegram_message_id": incoming.telegram_message_id,
                "final_publish_locations": [loc.name_ar for loc in locations],
                "published_text": text,
            }
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _merge_locations(left: list[ResolvedLocation], right: list[ResolvedLocation]) -> list[ResolvedLocation]:
        merged: dict[int, ResolvedLocation] = {}
        for location in [*left, *right]:
            previous = merged.get(location.location_id)
            if previous is None or location.confidence > previous.confidence:
                merged[location.location_id] = location
        return sorted(suppress_generic_standalone_locations(list(merged.values())), key=lambda item: item.name_ar)


def build_test_incoming(text: str, image_path: str | None = None) -> IncomingMessage:
    synthetic_id = int(message_hash(text, image_path)[:12], 16)
    return IncomingMessage(
        source_channel="local-test",
        telegram_message_id=synthetic_id,
        telegram_date=datetime.now(),
        text=text,
        image_path=str(Path(image_path)) if image_path else None,
    )

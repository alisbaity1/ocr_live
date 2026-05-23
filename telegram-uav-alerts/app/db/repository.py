from __future__ import annotations

from datetime import timedelta
from typing import Iterable

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from app.db.models import (
    AlertLocation,
    ClassifiedAlert,
    LebanonLocation,
    LocationAlias,
    OcrResult,
    PublishedAlert,
    SourceChannel,
    TelegramMessage,
)
from app.utils.time_utils import utcnow


class Repository:
    def __init__(self, session: Session):
        self.session = session

    def upsert_source_channel(self, username: str, title: str | None = None) -> SourceChannel:
        existing = self.session.scalar(
            select(SourceChannel).where(SourceChannel.channel_username == username)
        )
        if existing:
            if title:
                existing.channel_title = title
            existing.enabled = 1
            return existing
        channel = SourceChannel(channel_username=username, channel_title=title)
        self.session.add(channel)
        self.session.flush()
        return channel

    def get_or_create_message(
        self,
        source_channel: str,
        telegram_message_id: int,
        telegram_date,
        raw_text: str,
        has_image: bool,
        image_path: str | None,
        msg_hash: str,
    ) -> tuple[TelegramMessage, bool]:
        message = self.session.scalar(
            select(TelegramMessage).where(
                and_(
                    TelegramMessage.source_channel == source_channel,
                    TelegramMessage.telegram_message_id == telegram_message_id,
                )
            )
        )
        created = False
        if not message:
            message = TelegramMessage(
                source_channel=source_channel,
                telegram_message_id=telegram_message_id,
            )
            self.session.add(message)
            created = True
        message.telegram_date = telegram_date
        message.raw_text = raw_text
        message.has_image = int(has_image)
        message.image_path = image_path
        message.message_hash = msg_hash
        message.processed_at = utcnow()
        self.session.flush()
        return message, created

    def add_ocr_result(self, message_id: int, engine: str, text: str, confidence: float, notes: str) -> OcrResult:
        row = OcrResult(
            telegram_message_db_id=message_id,
            ocr_engine=engine,
            extracted_text=text,
            confidence=confidence,
            preprocessing_notes=notes,
        )
        self.session.add(row)
        self.session.flush()
        return row

    def add_classification(
        self,
        message_id: int,
        alert_type: str,
        valid: bool,
        confidence: float,
        reason: str,
        summary: str,
    ) -> ClassifiedAlert:
        row = ClassifiedAlert(
            telegram_message_db_id=message_id,
            alert_type=alert_type,
            is_valid_alert=int(valid),
            confidence=confidence,
            reason=reason,
            extracted_summary=summary,
        )
        self.session.add(row)
        self.session.flush()
        return row

    def add_alert_locations(self, classified_id: int, locations: Iterable[dict]) -> list[AlertLocation]:
        rows: list[AlertLocation] = []
        for item in locations:
            row = AlertLocation(
                classified_alert_id=classified_id,
                location_id=item.get("location_id"),
                raw_location_text=item.get("raw_location_text"),
                confidence=item.get("confidence"),
                resolver_reason=item.get("resolver_reason"),
                latitude=item.get("latitude"),
                longitude=item.get("longitude"),
            )
            self.session.add(row)
            rows.append(row)
        self.session.flush()
        return rows

    def add_publish_status(
        self,
        classified_id: int,
        destination: str,
        text: str | None,
        status: str,
        message_id: int | None = None,
        error: str | None = None,
    ) -> PublishedAlert:
        row = PublishedAlert(
            classified_alert_id=classified_id,
            destination_channel=destination,
            published_text=text,
            status=status,
            published_message_id=message_id,
            error_message=error,
        )
        self.session.add(row)
        self.session.flush()
        return row

    def recently_published_duplicate(
        self,
        destination: str,
        published_text: str,
        window_minutes: int,
    ) -> bool:
        cutoff = utcnow() - timedelta(minutes=window_minutes)
        existing = self.session.scalar(
            select(PublishedAlert.id)
            .where(
                PublishedAlert.destination_channel == destination,
                PublishedAlert.status == "published",
                PublishedAlert.published_text == published_text,
                PublishedAlert.created_at >= cutoff,
            )
            .limit(1)
        )
        return existing is not None

    def load_enabled_locations(self) -> list[LebanonLocation]:
        return list(
            self.session.scalars(
                select(LebanonLocation).order_by(LebanonLocation.priority_score.desc())
            )
        )

    def load_aliases(self) -> list[LocationAlias]:
        return list(self.session.scalars(select(LocationAlias)))

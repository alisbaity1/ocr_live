from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    DateTime,
    DECIMAL,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.utils.time_utils import utcnow


class Base(DeclarativeBase):
    pass


class SourceChannel(Base):
    __tablename__ = "source_channels"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    channel_username: Mapped[str | None] = mapped_column(String(255))
    channel_title: Mapped[str | None] = mapped_column(String(255))
    enabled: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class LebanonLocation(Base):
    __tablename__ = "lebanon_locations"
    __table_args__ = (UniqueConstraint("pcode", name="uq_location_pcode"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    primary_name_ar: Mapped[str] = mapped_column(String(255), nullable=False)
    primary_name_en: Mapped[str | None] = mapped_column(String(255))
    latitude: Mapped[float] = mapped_column(DECIMAL(10, 7), nullable=False)
    longitude: Mapped[float] = mapped_column(DECIMAL(10, 7), nullable=False)
    district_en: Mapped[str | None] = mapped_column(String(255))
    district_ar: Mapped[str | None] = mapped_column(String(255))
    governorate_en: Mapped[str | None] = mapped_column(String(255))
    governorate_ar: Mapped[str | None] = mapped_column(String(255))
    pcode: Mapped[str | None] = mapped_column(String(50))
    priority_score: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    aliases: Mapped[list["LocationAlias"]] = relationship(back_populates="location")


class LocationAlias(Base):
    __tablename__ = "location_aliases"
    __table_args__ = (
        Index("idx_alias_normalized", "alias_normalized"),
        UniqueConstraint("location_id", "alias_normalized", name="uq_location_alias"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    location_id: Mapped[int] = mapped_column(Integer, ForeignKey("lebanon_locations.id"), nullable=False)
    alias: Mapped[str] = mapped_column(String(255), nullable=False)
    alias_normalized: Mapped[str] = mapped_column(String(255), nullable=False)
    language: Mapped[str] = mapped_column(Enum("ar", "en", "mixed"), default="ar")
    confidence_weight: Mapped[float] = mapped_column(DECIMAL(4, 2), default=1.0)
    source: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    location: Mapped[LebanonLocation] = relationship(back_populates="aliases")


class TelegramMessage(Base):
    __tablename__ = "telegram_messages"
    __table_args__ = (UniqueConstraint("source_channel", "telegram_message_id", name="unique_msg"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    source_channel: Mapped[str | None] = mapped_column(String(255))
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger)
    telegram_date: Mapped[datetime | None] = mapped_column(DateTime)
    raw_text: Mapped[str | None] = mapped_column(Text(length=4_294_967_295))
    has_image: Mapped[int] = mapped_column(Integer, default=0)
    image_path: Mapped[str | None] = mapped_column(String(500))
    message_hash: Mapped[str | None] = mapped_column(String(128))
    processed_at: Mapped[datetime | None] = mapped_column(DateTime)


class OcrResult(Base):
    __tablename__ = "ocr_results"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    telegram_message_db_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("telegram_messages.id"))
    ocr_engine: Mapped[str | None] = mapped_column(String(100))
    extracted_text: Mapped[str | None] = mapped_column(Text(length=4_294_967_295))
    confidence: Mapped[float | None] = mapped_column(DECIMAL(5, 2))
    preprocessing_notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ClassifiedAlert(Base):
    __tablename__ = "classified_alerts"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    telegram_message_db_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("telegram_messages.id"))
    alert_type: Mapped[str] = mapped_column(Enum("uav", "drone", "not_relevant", "uncertain"), default="uncertain")
    is_valid_alert: Mapped[int] = mapped_column(Integer, default=0)
    confidence: Mapped[float | None] = mapped_column(DECIMAL(5, 2))
    reason: Mapped[str | None] = mapped_column(Text)
    extracted_summary: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class AlertLocation(Base):
    __tablename__ = "alert_locations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    classified_alert_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("classified_alerts.id"))
    location_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("lebanon_locations.id"))
    raw_location_text: Mapped[str | None] = mapped_column(String(255))
    confidence: Mapped[float | None] = mapped_column(DECIMAL(5, 2))
    resolver_reason: Mapped[str | None] = mapped_column(Text)
    latitude: Mapped[float | None] = mapped_column(DECIMAL(10, 7))
    longitude: Mapped[float | None] = mapped_column(DECIMAL(10, 7))


class PublishedAlert(Base):
    __tablename__ = "published_alerts"
    __table_args__ = (Index("idx_published_created", "created_at"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    classified_alert_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("classified_alerts.id"))
    destination_channel: Mapped[str | None] = mapped_column(String(255))
    published_message_id: Mapped[int | None] = mapped_column(BigInteger)
    published_text: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Enum("published", "skipped", "failed"), default="skipped")
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

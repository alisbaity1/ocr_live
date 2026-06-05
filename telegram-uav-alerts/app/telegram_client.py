from __future__ import annotations

import logging
from pathlib import Path

from telethon import TelegramClient, events
from telethon.tl.custom.message import Message

from app.config import Settings
from app.processor import AlertProcessor, IncomingMessage

logger = logging.getLogger(__name__)


def create_client(settings: Settings) -> TelegramClient:
    if not settings.telegram_api_id or not settings.telegram_api_hash:
        raise ValueError("TELEGRAM_API_ID and TELEGRAM_API_HASH are required")
    session_path = Path(settings.telegram_session_path)
    session_path.parent.mkdir(parents=True, exist_ok=True)
    return TelegramClient(str(session_path), settings.telegram_api_id, settings.telegram_api_hash)


class TelegramIngestion:
    def __init__(self, settings: Settings, client: TelegramClient, processor: AlertProcessor):
        self.settings = settings
        self.client = client
        self.processor = processor
        self.allowed_source_names = {
            self._normalize_source_name(channel)
            for channel in settings.telegram_source_channels
            if self._normalize_source_name(channel)
        }
        self.allowed_source_ids: set[int] = set()

    async def start(self) -> None:
        if not self.settings.telegram_source_channels:
            raise ValueError("TELEGRAM_SOURCE_CHANNELS is empty")
        self.settings.image_dir.mkdir(parents=True, exist_ok=True)
        await self._resolve_source_channels()
        self.client.add_event_handler(self._handle_new_message, events.NewMessage())
        self.client.add_event_handler(self._handle_edited_message, events.MessageEdited())
        logger.info(
            "telegram ingestion started",
            extra={
                "_channels": self.settings.telegram_source_channels,
                "_allowed_source_names": sorted(self.allowed_source_names),
                "_allowed_source_ids": sorted(self.allowed_source_ids),
            },
        )
        await self.client.run_until_disconnected()

    async def _handle_new_message(self, event) -> None:
        await self._handle_message(event.message, edited=False)

    async def _handle_edited_message(self, event) -> None:
        await self._handle_message(event.message, edited=True)

    async def _handle_message(self, message: Message, edited: bool) -> None:
        try:
            chat = await message.get_chat()
            source = getattr(chat, "username", None) or getattr(chat, "title", None) or str(getattr(message, "chat_id", "unknown"))
            source = f"@{source}" if source and not str(source).startswith("@") else str(source)
            if not self._is_allowed_source(chat, message, source):
                return
            image_path = await self._download_image(message, source)
            incoming = IncomingMessage(
                source_channel=source,
                telegram_message_id=message.id,
                telegram_date=message.date.replace(tzinfo=None) if message.date else None,
                text=message.raw_text or "",
                image_path=image_path,
            )
            logger.info(
                "telegram message received",
                extra={"_source": source, "_message_id": message.id, "_edited": edited, "_has_image": bool(image_path)},
            )
            await self.processor.process(incoming)
        except Exception as exc:
            logger.exception("telegram message handler failed", extra={"_error": str(exc)})

    async def _resolve_source_channels(self) -> None:
        for requested in self.settings.telegram_source_channels:
            try:
                entity = await self.client.get_entity(requested)
                entity_id = getattr(entity, "id", None)
                username = getattr(entity, "username", None)
                title = getattr(entity, "title", None)
                if entity_id is not None:
                    self.allowed_source_ids.add(int(entity_id))
                for value in (requested, username, title):
                    normalized = self._normalize_source_name(value)
                    if normalized:
                        self.allowed_source_names.add(normalized)
                await self.client.get_messages(entity, limit=1)
                logger.info(
                    "telegram source channel resolved",
                    extra={
                        "_requested": requested,
                        "_entity_id": entity_id,
                        "_username": username,
                        "_title": title,
                    },
                )
            except Exception as exc:
                logger.warning(
                    "telegram source channel not readable",
                    extra={"_requested": requested, "_error": f"{type(exc).__name__}: {exc}"},
                )

    def _is_allowed_source(self, chat, message: Message, source: str) -> bool:
        source_names = {
            self._normalize_source_name(source),
            self._normalize_source_name(getattr(chat, "username", None)),
            self._normalize_source_name(getattr(chat, "title", None)),
        }
        if any(name in self.allowed_source_names for name in source_names if name):
            return True
        candidate_ids = {
            getattr(chat, "id", None),
            getattr(message, "chat_id", None),
        }
        for candidate in candidate_ids:
            if candidate is None:
                continue
            try:
                numeric = abs(int(candidate))
            except (TypeError, ValueError):
                continue
            if numeric in self.allowed_source_ids:
                return True
            channel_id = str(numeric)
            if channel_id.startswith("100"):
                try:
                    if int(channel_id[3:]) in self.allowed_source_ids:
                        return True
                except ValueError:
                    pass
        return False

    @staticmethod
    def _normalize_source_name(value) -> str:
        return str(value or "").strip().lower().lstrip("@")

    async def _download_image(self, message: Message, source: str) -> str | None:
        if not self.settings.save_images:
            return None
        if not (message.photo or (message.document and str(getattr(message.document, "mime_type", "")).startswith("image/"))):
            return None
        safe_source = source.replace("@", "").replace("/", "_")
        destination = self.settings.image_dir / safe_source / f"{message.id}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            downloaded = await message.download_media(file=str(destination))
        except Exception as exc:
            logger.warning("image download failed", extra={"_error": str(exc), "_message_id": message.id})
            return None
        logger.info("image downloaded", extra={"_path": downloaded})
        return str(downloaded) if downloaded else None

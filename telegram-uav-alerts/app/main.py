from __future__ import annotations

import argparse
import asyncio
import logging

from sqlalchemy import select

from app.config import load_settings
from app.db.database import create_session_factory
from app.db.models import TelegramMessage
from app.db.repository import Repository
from app.processor import AlertProcessor, IncomingMessage, build_test_incoming
from app.publisher.telegram_publisher import TelegramPublisher
from app.telegram_client import TelegramIngestion, create_client
from app.utils.logging import configure_logging
from app.utils.singleton import singleton_lock

logger = logging.getLogger(__name__)


async def run_service() -> None:
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_dir)
    lock_path = settings.image_dir.parent / "telegram-uav-alerts.pid"
    with singleton_lock(lock_path) as acquired:
        if not acquired:
            return
        session_factory = create_session_factory(settings)
        register_source_channels(session_factory, settings.telegram_source_channels)
        client = create_client(settings)
        await client.start()
        publisher = TelegramPublisher(client, settings.telegram_destination_channel)
        processor = AlertProcessor(settings, session_factory, publisher)
        ingestion = TelegramIngestion(settings, client, processor)
        await ingestion.start()


async def login() -> None:
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_dir)
    client = create_client(settings)
    await client.start()
    try:
        me = await client.get_me()
        print("Telegram login OK")
        print(f"id={getattr(me, 'id', None)}")
        print(f"phone={getattr(me, 'phone', None)}")
        print(f"username={getattr(me, 'username', None)}")
    finally:
        await client.disconnect()


async def whoami() -> None:
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_dir)
    client = create_client(settings)
    await client.connect()
    try:
        if not await client.is_user_authorized():
            print("Telegram session is not authorized")
            return
        me = await client.get_me()
        print(f"id={getattr(me, 'id', None)}")
        print(f"phone={getattr(me, 'phone', None)}")
        print(f"username={getattr(me, 'username', None)}")
        print(f"first_name={getattr(me, 'first_name', None)}")
        print(f"last_name={getattr(me, 'last_name', None)}")
    finally:
        await client.disconnect()


async def test_text(text: str) -> None:
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_dir)
    session_factory = create_session_factory(settings)
    processor = AlertProcessor(settings, session_factory, publisher=None)
    result = await processor.process(build_test_incoming(text))
    print_result(result)


async def test_image(path: str) -> None:
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_dir)
    session_factory = create_session_factory(settings)
    processor = AlertProcessor(settings, session_factory, publisher=None)
    result = await processor.process(build_test_incoming("", path))
    print_result(result)


async def replay(limit: int) -> None:
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_dir)
    session_factory = create_session_factory(settings)
    processor = AlertProcessor(settings, session_factory, publisher=None)
    session = session_factory()
    try:
        rows = list(
            session.scalars(
                select(TelegramMessage)
                .order_by(TelegramMessage.processed_at.desc())
                .limit(limit)
            )
        )
    finally:
        session.close()
    for row in rows:
        result = await processor.process(
            IncomingMessage(
                source_channel=row.source_channel or "replay",
                telegram_message_id=int(row.telegram_message_id or row.id),
                telegram_date=row.telegram_date,
                text=row.raw_text or "",
                image_path=row.image_path,
            )
        )
        print_result(result)


def print_result(result) -> None:
    print(f"status={result.status}")
    print(f"reason={result.reason}")
    print(f"alert_type={result.classification.alert_type}")
    print(f"confidence={result.classification.confidence:.1f}")
    print("locations=" + ", ".join(loc.name_ar for loc in result.locations))
    if result.published_text:
        print("--- formatted alert ---")
        print(result.published_text)


def register_source_channels(session_factory, channels: list[str]) -> None:
    session = session_factory()
    try:
        repo = Repository(session)
        for channel in channels:
            repo.upsert_source_channel(channel)
        session.commit()
    except Exception:
        session.rollback()
        logger.exception("failed to register source channels")
        raise
    finally:
        session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Telegram UAV Alert Extractor")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run")
    sub.add_parser("login")
    sub.add_parser("whoami")
    image_parser = sub.add_parser("test-image")
    image_parser.add_argument("path")
    text_parser = sub.add_parser("test-text")
    text_parser.add_argument("text")
    replay_parser = sub.add_parser("replay")
    replay_parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run_service())
    elif args.command == "login":
        asyncio.run(login())
    elif args.command == "whoami":
        asyncio.run(whoami())
    elif args.command == "test-image":
        asyncio.run(test_image(args.path))
    elif args.command == "test-text":
        asyncio.run(test_text(args.text))
    elif args.command == "replay":
        asyncio.run(replay(args.limit))


if __name__ == "__main__":
    main()

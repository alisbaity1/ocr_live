from __future__ import annotations

import logging

from telethon import TelegramClient

logger = logging.getLogger(__name__)


class TelegramPublisher:
    def __init__(self, client: TelegramClient, destination_channel: str):
        self.client = client
        self.destination_channel = destination_channel

    async def publish(self, text: str) -> int | None:
        message = await self.client.send_message(self.destination_channel, text)
        logger.info(
            "published alert",
            extra={"_destination": self.destination_channel, "_message_id": getattr(message, "id", None)},
        )
        return getattr(message, "id", None)


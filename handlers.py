"""
Handlers for signal dispatching (Webhook, Telegram, Console, Execution Bot).
"""

import asyncio
import json
import logging
import urllib.request
from abc import ABC, abstractmethod
from typing import Dict, Any

from models import Signal

logger = logging.getLogger(__name__)


class BaseSignalHandler(ABC):
    """Abstract base class for signal dispatch handlers."""

    @abstractmethod
    async def handle_signal(self, signal: Signal) -> None:
        """Process and dispatch a trading signal payload."""
        pass


class ConsoleAlertHandler(BaseSignalHandler):
    """Prints formatted signal alerts to the console / logs."""

    async def handle_signal(self, signal: Signal) -> None:
        logger.info(
            f"🚨 [ALERT HANDLER] {signal.signal_type} Signal Triggered for {signal.symbol}! "
            f"Reason: {signal.reason}"
        )


class WebhookHandler(BaseSignalHandler):
    """Dispatches signal payloads to a remote HTTP webhook endpoint."""

    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url

    async def handle_signal(self, signal: Signal) -> None:
        if not self.webhook_url:
            return

        def _send() -> None:
            data = json.dumps(signal.to_dict()).encode("utf-8")
            req = urllib.request.Request(
                self.webhook_url,
                data=data,
                headers={"Content-Type": "application/json", "User-Agent": "TradingBot/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                logger.info(f"Webhook response status: {resp.status}")

        try:
            logger.info(f"Dispatching {signal.signal_type} signal to Webhook: {self.webhook_url}")
            await asyncio.to_thread(_send)
        except Exception as e:
            logger.error(f"Failed to send webhook notification: {e}")


class TelegramAlertHandler(BaseSignalHandler):
    """Dispatches formatted message alerts to a Telegram chat via Telegram Bot API."""

    def __init__(self, bot_token: str, chat_id: str):
        self.bot_token = bot_token
        self.chat_id = chat_id

    async def handle_signal(self, signal: Signal) -> None:
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram handler missing bot_token or chat_id; skipping.")
            return

        text = (
            f"🚨 *TRADING SIGNAL ALERT*\n"
            f"*Symbol:* `{signal.symbol}`\n"
            f"*Signal:* `{signal.signal_type}`\n"
            f"*Timestamp:* `{signal.timestamp}`\n"
            f"*Reason:* {signal.reason}"
        )

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"

        def _send() -> None:
            data = json.dumps({
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "Markdown",
            }).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                logger.info(f"Telegram alert sent. Response status: {resp.status}")

        try:
            logger.info(f"Dispatching {signal.signal_type} signal to Telegram Chat {self.chat_id}...")
            await asyncio.to_thread(_send)
        except Exception as e:
            logger.error(f"Failed to send Telegram alert: {e}")


class ExecutionBotModuleHandler(BaseSignalHandler):
    """Stub/Integration handler for order execution systems."""

    async def handle_signal(self, signal: Signal) -> None:
        logger.info(
            f"⚡ [EXECUTION BOT MODULE] Received {signal.signal_type} order signal for {signal.symbol}. "
            f"Ready for position sizing and exchange order placement."
        )

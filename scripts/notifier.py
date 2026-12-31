"""Telegram alerts.

Credentials are resolved from TELEGRAM_TOKEN / TELEGRAM_CHAT_ID env vars first,
then config['telegram']. With no credentials the notifier is disabled and only
logs. send_message never raises: a failed alert must not affect trading state.
"""

import os
from typing import Any, Dict

import requests

from .logger import get_logger

logger = get_logger(__name__)

TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"


class Notifier:
    def __init__(self, config: Dict[str, Any]) -> None:
        telegram_cfg = config.get("telegram") or {}
        self.token = os.environ.get("TELEGRAM_TOKEN") or telegram_cfg.get("token") or ""
        self.chat_id = os.environ.get("TELEGRAM_CHAT_ID") or telegram_cfg.get("chat_id") or ""
        self.enabled = bool(self.token and self.chat_id)
        if not self.enabled:
            logger.info("Telegram not configured — alerts will only be logged")

    def send_message(self, message: str) -> bool:
        """Send an alert. Returns False (and logs) on any failure; never raises."""
        if not self.enabled:
            logger.info("[alert] %s", message)
            return False
        try:
            response = requests.post(
                TELEGRAM_API.format(token=self.token),
                json={"chat_id": self.chat_id, "text": message[:4000]},
                timeout=10,
            )
            response.raise_for_status()
            return True
        except Exception as exc:
            logger.warning("Telegram alert failed (%s): %s", type(exc).__name__, message)
            return False


if __name__ == '__main__':
    import yaml
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    Notifier(config).send_message('Hello from the trading bot!')

"""Exchange interface wrapping ccxt.

API keys are resolved in this priority order:
1. Environment variables: EXCHANGE_API_KEY, EXCHANGE_SECRET_KEY, EXCHANGE_NAME
2. Passed config dict (config['exchange'])

This ensures secrets are never hard-coded in config files for live deployments.
"""

import os
import uuid
from typing import Dict, Iterable, Optional

import ccxt
from .logger import get_logger

logger = get_logger(__name__)

PLACEHOLDER_KEYS = {"", "YOUR_API_KEY", "YOUR_LIVE_API_KEY", "YOUR_SECRET_KEY", "YOUR_LIVE_SECRET_KEY"}


class ExchangeDataError(RuntimeError):
    """Account or market data could not be fetched; the caller must skip the cycle."""


class OrderRejectedError(RuntimeError):
    """The exchange definitively rejected the order — nothing was filled."""


class OrderStatusUnknownError(RuntimeError):
    """The order may or may not have been placed (timeout, network error).

    The position must be reconciled manually before trading that symbol again.
    """

    def __init__(self, message: str, client_order_id: str) -> None:
        super().__init__(message)
        self.client_order_id = client_order_id


def new_client_order_id() -> str:
    """Short unique id so an order can be looked up after a network failure."""
    return f"ctb{uuid.uuid4().hex[:20]}"


class Exchange:
    """ccxt exchange wrapper with environment-variable key injection."""

    def __init__(self, config: dict) -> None:
        """Initialize the exchange connection.

        API key resolution order:
        1. EXCHANGE_API_KEY / EXCHANGE_SECRET_KEY env vars
        2. config['exchange']['api_key'] / 'secret_key'

        Args:
            config: Full bot configuration dictionary.
        """
        exchange_config = config.get("exchange", {})

        # Prefer env vars for live deployments (never commit secrets to config)
        api_key = (
            os.environ.get("EXCHANGE_API_KEY")
            or exchange_config.get("api_key", "")
        )
        secret_key = (
            os.environ.get("EXCHANGE_SECRET_KEY")
            or exchange_config.get("secret_key", "")
        )
        exchange_name = (
            os.environ.get("EXCHANGE_NAME")
            or exchange_config.get("name", "binance")
        )

        self.has_credentials = api_key not in PLACEHOLDER_KEYS and secret_key not in PLACEHOLDER_KEYS
        if not self.has_credentials:
            logger.warning(
                "Exchange API key not set. Set EXCHANGE_API_KEY env var or "
                "config['exchange']['api_key'] for live trading. "
                "Dry-run and market data will still work on public endpoints."
            )

        sandbox = (
            os.environ.get("EXCHANGE_SANDBOX", "").lower() == "true"
            or exchange_config.get("sandbox", False)
        )

        try:
            exchange_cls = getattr(ccxt, exchange_name, None)
            if exchange_cls is None:
                raise ValueError(f"Unknown exchange: {exchange_name}")
            self.exchange = exchange_cls({
                "apiKey": api_key,
                "secret": secret_key,
                "enableRateLimit": True,
            })
            if sandbox:
                self.exchange.set_sandbox_mode(True)
                logger.info("Exchange initialized: %s (SANDBOX/TESTNET)", exchange_name)
            else:
                logger.info("Exchange initialized: %s", exchange_name)
        except Exception as exc:
            logger.error("Error connecting to exchange %s: %s", exchange_name, exc)
            raise

    def get_balance(self, currency: str) -> dict:
        """Fetch current balance for a currency.

        Returns:
            Dict with 'free', 'used', 'total' keys (zeros if the currency is absent).

        Raises:
            ExchangeDataError: if the balance could not be fetched. Never
            returns fake zeros on failure — that would look like a 100% loss.
        """
        try:
            return self.exchange.fetch_balance().get(currency, {"free": 0.0, "used": 0.0, "total": 0.0})
        except Exception as exc:
            raise ExchangeDataError(f"Error fetching balance for {currency}: {exc}") from exc

    def get_equity(self, quote: str, symbols: Iterable[str], prices: Dict[str, float]) -> float:
        """Total account equity in the quote currency.

        Equity = total quote balance + total holdings of each traded base asset
        valued at its current price. Unlike the free balance, this does not
        drop when cash moves into a position.

        Raises:
            ExchangeDataError: if balances or a needed price are unavailable.
        """
        try:
            balances = self.exchange.fetch_balance()
        except Exception as exc:
            raise ExchangeDataError(f"Error fetching balances: {exc}") from exc
        equity = float((balances.get(quote) or {}).get("total") or 0.0)
        for base in {s.split("/")[0] for s in symbols}:
            held = float((balances.get(base) or {}).get("total") or 0.0)
            if held == 0.0:
                continue
            symbol = f"{base}/{quote}"
            price = prices.get(symbol) or self.get_price(symbol)
            equity += held * price
        return equity

    def get_price(self, symbol: str) -> float:
        """Fetch last traded price for a symbol.

        Raises:
            ExchangeDataError: if the price could not be fetched or is not positive.
        """
        try:
            price = float(self.exchange.fetch_ticker(symbol)["last"])
        except Exception as exc:
            raise ExchangeDataError(f"Error fetching price for {symbol}: {exc}") from exc
        if price <= 0:
            raise ExchangeDataError(f"Non-positive price for {symbol}: {price}")
        return price

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> list:
        """Fetch OHLCV candles from the exchange.

        Returns:
            List of [timestamp, open, high, low, close, volume] rows, or [] on error.
        """
        try:
            return self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        except Exception as exc:
            logger.error("Error fetching OHLCV for %s (%s, limit=%d): %s", symbol, timeframe, limit, exc)
            return []

    def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: Optional[float] = None,
        client_order_id: Optional[str] = None,
    ) -> dict:
        """Place an order on the exchange.

        Args:
            symbol: Trading pair (e.g., "BTC/USDT").
            order_type: "market" or "limit".
            side: "buy" or "sell".
            amount: Order size in base currency.
            price: Limit price (required for limit orders, ignored for market).
            client_order_id: Idempotency id sent to the exchange; generated if omitted.

        Returns:
            Order dict from ccxt.

        Raises:
            OrderRejectedError: the exchange refused the order (nothing filled).
            OrderStatusUnknownError: network/timeout — the order may have filled.
        """
        client_order_id = client_order_id or new_client_order_id()
        params = {"clientOrderId": client_order_id}
        try:
            order = self.exchange.create_order(symbol, order_type, side, amount, price, params)
        except ccxt.NetworkError as exc:
            # Includes RequestTimeout: the request may have reached the exchange.
            raise OrderStatusUnknownError(
                f"{side} {amount:.6f} {symbol}: {exc}", client_order_id
            ) from exc
        except ccxt.ExchangeError as exc:
            raise OrderRejectedError(f"{side} {amount:.6f} {symbol} rejected: {exc}") from exc
        except Exception as exc:
            raise OrderStatusUnknownError(
                f"{side} {amount:.6f} {symbol}: unexpected error {exc}", client_order_id
            ) from exc
        if not order:
            raise OrderStatusUnknownError(
                f"{side} {amount:.6f} {symbol}: empty order response", client_order_id
            )
        logger.info(
            "Order created: %s %s %s %.6f @ %s | id=%s client_id=%s status=%s",
            symbol, side, order_type, amount, price or "market",
            order.get("id"), client_order_id, order.get("status"),
        )
        return order


if __name__ == "__main__":
    import yaml
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    exchange = Exchange(config)
    print(exchange.get_balance("USDT"))
    print(exchange.get_price("BTC/USDT"))

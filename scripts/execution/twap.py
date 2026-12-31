"""TWAP executor — splits a large, already-approved order into time-weighted slices.

Safety rules (this module never decides WHETHER to trade, only HOW):
- It is only called from scripts.bot.execute_trade, after the RiskDecision
  authorization check, with the approved base-currency amount.
- It talks to the scripts.exchange.Exchange wrapper (never the raw ccxt
  client), and every slice carries its own clientOrderId.
- The slices never add up to more than the approved amount. There is no
  "fall back to one full-size order" path: a rejected slice stops the run.
- A slice whose outcome is unknown (timeout, network error) stops the run and
  raises TWAPOutcomeUnknownError carrying what had filled before it, so the
  caller can record that much and block the symbol until reconciled.
"""

import logging
import time
from typing import Any, Callable, Dict, List, Optional

from scripts.exchange import OrderRejectedError, OrderStatusUnknownError, new_client_order_id

logger = logging.getLogger(__name__)


class TWAPOutcomeUnknownError(OrderStatusUnknownError):
    """A slice's outcome is unknown. ``filled``/``average_price`` cover the
    slices confirmed before it; ``client_order_id`` names the unknown slice."""

    def __init__(self, message: str, client_order_id: str, filled: float,
                 average_price: Optional[float], slice_client_ids: List[str]) -> None:
        super().__init__(message, client_order_id)
        self.filled = filled
        self.average_price = average_price
        self.slice_client_ids = slice_client_ids


def _slice_fill(order: Dict[str, Any], requested: float, fallback_price: float) -> tuple:
    """(filled amount, average price) of one slice, or raise if not confirmed filled."""
    filled = order.get("filled")
    if filled is None:
        if order.get("status") != "closed":
            raise ValueError(f"slice status {order.get('status')!r} without a filled amount")
        filled = requested
    filled = float(filled)
    if filled <= 0:
        raise ValueError(f"slice reported filled={filled}")
    price = float(order.get("average") or order.get("price") or fallback_price)
    return min(filled, requested), price


class TWAPExecutor:
    """Splits a large order into equal slices executed over time."""

    def __init__(self, config: Dict[str, Any]) -> None:
        exec_cfg = config.get("execution") or {}
        self._enabled: bool = bool(exec_cfg.get("twap_enabled", False))
        self._min_size_usdt: float = float(exec_cfg.get("twap_min_size_usdt", 1000.0))
        self._default_slices: int = max(1, int(exec_cfg.get("twap_slices", 5)))
        self._default_interval: int = max(0, int(exec_cfg.get("twap_interval_seconds", 60)))

    @property
    def slices(self) -> int:
        return self._default_slices

    def should_use_twap(self, trade_amount_usdt: float) -> bool:
        return self._enabled and self._default_slices > 1 and trade_amount_usdt > self._min_size_usdt

    def execute(
        self,
        exchange: Any,
        symbol: str,
        side: str,
        total_amount: float,
        reference_price: float,
        should_abort: Optional[Callable[[], bool]] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Dict[str, Any]:
        """Execute ``total_amount`` (base currency) in equal market slices.

        Args:
            exchange: scripts.exchange.Exchange (create_order with client_order_id).
            reference_price: Price used when the exchange reports no fill price.
            should_abort: Checked before every slice after the first; True stops
                the run (e.g. circuit breaker tripped, shutdown requested).
            sleep: Injected for tests.

        Returns:
            {"filled", "average_price", "slice_client_ids", "slices_done", "stopped_reason"}.
            filled may be 0 if the first slice was rejected.

        Raises:
            TWAPOutcomeUnknownError: a slice's outcome is unknown.
        """
        if total_amount <= 0:
            raise ValueError(f"TWAP total_amount must be positive, got {total_amount}")
        slices = self._default_slices
        slice_amount = total_amount / slices
        filled_total = 0.0
        notional = 0.0
        client_ids: List[str] = []
        stopped: Optional[str] = None

        logger.info("TWAP %s %s: total=%.6f in %d slices every %ds",
                    side.upper(), symbol, total_amount, slices, self._default_interval)

        for i in range(slices):
            if i > 0:
                if should_abort is not None and should_abort():
                    stopped = "aborted"
                    logger.warning("TWAP %s stopped before slice %d/%d (abort requested)",
                                   symbol, i + 1, slices)
                    break
                sleep(self._default_interval)
            client_id = new_client_order_id()
            try:
                order = exchange.create_order(symbol, "market", side, slice_amount,
                                              client_order_id=client_id)
            except OrderRejectedError as exc:
                stopped = f"slice {i + 1} rejected: {exc}"
                logger.error("TWAP %s slice %d/%d rejected — stopping: %s", symbol, i + 1, slices, exc)
                break
            except OrderStatusUnknownError as exc:
                avg = notional / filled_total if filled_total > 0 else None
                raise TWAPOutcomeUnknownError(
                    f"TWAP slice {i + 1}/{slices} outcome unknown: {exc}", exc.client_order_id,
                    filled_total, avg, client_ids,
                ) from exc
            try:
                got, price = _slice_fill(order, slice_amount, reference_price)
            except ValueError as exc:
                avg = notional / filled_total if filled_total > 0 else None
                raise TWAPOutcomeUnknownError(
                    f"TWAP slice {i + 1}/{slices} not confirmed filled: {exc}", client_id,
                    filled_total, avg, client_ids,
                ) from exc
            client_ids.append(client_id)
            filled_total += got
            notional += got * price
            logger.info("TWAP %s slice %d/%d filled %.6f @ %.4f (client_id=%s)",
                        symbol, i + 1, slices, got, price, client_id)

        return {
            "filled": filled_total,
            "average_price": notional / filled_total if filled_total > 0 else None,
            "slice_client_ids": client_ids,
            "slices_done": len(client_ids),
            "stopped_reason": stopped,
        }

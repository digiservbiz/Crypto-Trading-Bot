"""TWAP executor — splits large orders into time-weighted slices."""
import logging
import time
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class TWAPExecutor:
    """Splits a large order into equal slices executed over time."""

    def __init__(self, config: Dict[str, Any]) -> None:
        exec_cfg = config.get("execution", {})
        self._enabled: bool = exec_cfg.get("twap_enabled", False)
        self._min_size_usdt: float = exec_cfg.get("twap_min_size_usdt", 1000.0)
        self._default_slices: int = exec_cfg.get("twap_slices", 5)
        self._default_interval: int = exec_cfg.get("twap_interval_seconds", 60)

    def should_use_twap(self, trade_amount_usdt: float) -> bool:
        return self._enabled and trade_amount_usdt > self._min_size_usdt

    def execute(
        self,
        exchange_client,
        symbol: str,
        side: str,
        total_amount: float,
        slices: int = None,
        interval_seconds: int = None,
        dry_run: bool = False,
    ) -> List[Dict[str, Any]]:
        """Execute total_amount in equal slices with time gaps between them.

        Falls back to a single market order if the first slice fails.

        Returns:
            List of order result dicts (one per slice executed).
        """
        slices = slices or self._default_slices
        interval_seconds = interval_seconds or self._default_interval
        slice_amount = total_amount / slices
        results: List[Dict[str, Any]] = []

        logger.info(
            "TWAP %s %s: total=%.6f in %d slices every %ds",
            side.upper(), symbol, total_amount, slices, interval_seconds
        )

        for i in range(slices):
            if dry_run:
                results.append({"slice": i + 1, "status": "dry_run", "amount": slice_amount})
                logger.info("[DRY RUN] TWAP slice %d/%d: %s %.6f %s",
                            i + 1, slices, side, slice_amount, symbol)
                if i < slices - 1:
                    time.sleep(interval_seconds)
                continue

            try:
                order = exchange_client.create_order(symbol, "market", side, slice_amount)
                results.append(order or {"slice": i + 1, "status": "none"})
                logger.info("TWAP slice %d/%d placed: %s", i + 1, slices, order)
            except Exception as exc:
                logger.error("TWAP slice %d/%d failed: %s", i + 1, slices, exc)
                if i == 0:
                    # First slice failed — fall back to single order
                    logger.warning("TWAP first-slice failed — falling back to single order")
                    try:
                        order = exchange_client.create_order(symbol, "market", side, total_amount)
                        return [order or {"status": "fallback"}]
                    except Exception as exc2:
                        logger.error("Fallback single order also failed: %s", exc2)
                        return results
                # Subsequent slice failed — stop and return what we have
                break

            if i < slices - 1:
                time.sleep(interval_seconds)

        return results

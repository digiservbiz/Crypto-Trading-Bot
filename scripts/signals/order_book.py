"""Order book depth imbalance signal via ccxt."""
import logging

logger = logging.getLogger(__name__)


def fetch_order_book_imbalance(symbol: str, exchange_client, depth: int = 20) -> float:
    """Compute bid/ask volume imbalance from the live order book.

    Returns:
        (bid_vol - ask_vol) / (bid_vol + ask_vol) in [-1.0, 1.0].
        Positive = more bids than asks (bullish pressure).
        0.0 on any error.
    """
    try:
        ob = exchange_client.fetch_order_book(symbol, limit=depth)
        bid_vol = sum(qty for _, qty in ob["bids"][:depth])
        ask_vol = sum(qty for _, qty in ob["asks"][:depth])
        total = bid_vol + ask_vol
        if total == 0:
            return 0.0
        signal = (bid_vol - ask_vol) / total
        logger.debug("[%s] Order book imbalance=%.3f", symbol, signal)
        return float(max(-1.0, min(1.0, signal)))
    except Exception as exc:
        logger.debug("Order book fetch failed for %s: %s", symbol, exc)
        return 0.0

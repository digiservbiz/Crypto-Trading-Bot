"""Liquidation heatmap signal from Coinalyze free API."""
import logging

logger = logging.getLogger(__name__)

_SYMBOL_MAP = {
    "BTC/USDT": "BTCUSDT_PERP.A",
    "ETH/USDT": "ETHUSDT_PERP.A",
    "BNB/USDT": "BNBUSDT_PERP.A",
    "SOL/USDT": "SOLUSDT_PERP.A",
}


def fetch_liquidation_signal(symbol: str) -> float:
    """Fetch 24-hour liquidation data from Coinalyze and compute a signal.

    High short liquidations relative to longs → price may continue up → positive.
    High long liquidations relative to shorts → price may continue down → negative.
    Formula: (short_liq - long_liq) / (short_liq + long_liq + 1), clamped to [-1, 1].

    Returns 0.0 on any error or unknown symbol.
    """
    coinalyze_symbol = _SYMBOL_MAP.get(symbol)
    if not coinalyze_symbol:
        return 0.0

    try:
        import httpx
        resp = httpx.get(
            "https://api.coinalyze.net/v1/liquidation-history",
            params={
                "symbols": coinalyze_symbol,
                "interval": "1hour",
                "limit": 24,
            },
            timeout=8.0,
        )
        resp.raise_for_status()
        data = resp.json()

        # data may be a list or dict depending on API version
        rows = data if isinstance(data, list) else data.get("data", [])
        if not rows:
            return 0.0

        long_liq = sum(float(r.get("long_liquidations", r.get("longLiquidations", 0)) or 0) for r in rows)
        short_liq = sum(float(r.get("short_liquidations", r.get("shortLiquidations", 0)) or 0) for r in rows)
        signal = (short_liq - long_liq) / (short_liq + long_liq + 1)
        signal = float(max(-1.0, min(1.0, signal)))
        logger.debug("[%s] Liquidations long=%.0f short=%.0f signal=%.3f",
                     symbol, long_liq, short_liq, signal)
        return signal
    except Exception as exc:
        logger.debug("Liquidation fetch failed for %s: %s", symbol, exc)
        return 0.0

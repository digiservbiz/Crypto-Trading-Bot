"""Binance perpetual futures funding rate signal."""
import logging

logger = logging.getLogger(__name__)

_SYMBOL_MAP = {
    "BTC/USDT": "BTCUSDT",
    "ETH/USDT": "ETHUSDT",
    "BNB/USDT": "BNBUSDT",
    "SOL/USDT": "SOLUSDT",
    "XRP/USDT": "XRPUSDT",
}


def _to_futures_symbol(symbol: str) -> str:
    return _SYMBOL_MAP.get(symbol, symbol.replace("/", ""))


def fetch_funding_rate_signal(symbol: str, testnet: bool = False) -> float:
    """Fetch Binance funding rate and return a [-1.0, 1.0] signal.

    High positive funding rate → too many longs → bearish signal (negative).
    High negative funding rate → too many shorts → bullish signal (positive).

    Returns 0.0 on any error.
    """
    try:
        import httpx
        futures_symbol = _to_futures_symbol(symbol)
        base = "https://testnet.binancefuture.com" if testnet else "https://fapi.binance.com"
        url = f"{base}/fapi/v1/premiumIndex?symbol={futures_symbol}"
        resp = httpx.get(url, timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
        rate = float(data["lastFundingRate"])
        signal = max(-1.0, min(1.0, -rate / 0.001))
        logger.debug("[%s] Funding rate=%.6f  signal=%.3f", symbol, rate, signal)
        return signal
    except Exception as exc:
        logger.debug("Funding rate fetch failed for %s: %s", symbol, exc)
        return 0.0

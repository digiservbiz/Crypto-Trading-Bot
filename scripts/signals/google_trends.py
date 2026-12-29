"""Google Trends interest signal for crypto symbols using pytrends."""
import logging
from datetime import datetime
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

_KEYWORD_MAP = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "BNB": "binance coin",
    "SOL": "solana",
    "XRP": "ripple",
    "ADA": "cardano",
    "DOGE": "dogecoin",
}

# Cache: symbol+hour -> (signal, fetched_at_hour)
_cache: Dict[str, Tuple[float, int]] = {}


def _symbol_to_keyword(symbol: str) -> str:
    base = symbol.split("/")[0].upper()
    return _KEYWORD_MAP.get(base, base.lower())


def fetch_trends_signal(symbol: str) -> float:
    """Fetch Google Trends interest for the symbol's base currency.

    Normalises the most recent hourly value vs the 7-day mean.
    Results are cached for 1 hour to avoid rate limits.

    Returns:
        Normalised signal in [-1.0, 1.0], or 0.0 on any error.
    """
    cache_key = symbol + str(datetime.utcnow().hour)
    if cache_key in _cache:
        return _cache[cache_key][0]

    try:
        from pytrends.request import TrendReq
        import numpy as np

        keyword = _symbol_to_keyword(symbol)
        pt = TrendReq(hl="en-US", tz=0, timeout=(10, 25))
        pt.build_payload([keyword], timeframe="now 7-d")
        df = pt.interest_over_time()
        if df is None or df.empty or keyword not in df.columns:
            return 0.0

        series = df[keyword].astype(float)
        mean = series.mean()
        std = series.std() + 1e-9
        current = float(series.iloc[-1])
        signal = float(max(-1.0, min(1.0, (current - mean) / std)))
        logger.debug("[%s] Trends keyword=%s current=%.1f mean=%.1f signal=%.3f",
                     symbol, keyword, current, mean, signal)
        _cache[cache_key] = (signal, datetime.utcnow().hour)
        return signal
    except Exception as exc:
        logger.debug("Google Trends fetch failed for %s: %s", symbol, exc)
        return 0.0

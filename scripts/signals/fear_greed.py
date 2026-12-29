"""Fear & Greed index signal from alternative.me (free, no API key needed)."""
import logging

logger = logging.getLogger(__name__)


def fetch_fear_greed_signal() -> float:
    """Fetch the current Fear & Greed index and return a [-1.0, 1.0] signal.

    Returns:
        +1.0 at extreme fear (value=0, buy signal),
        -1.0 at extreme greed (value=100, sell signal),
        0.0 on any error.
    """
    try:
        import httpx
        resp = httpx.get("https://api.alternative.me/fng/?limit=1", timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
        value = int(data["data"][0]["value"])
        signal = (50 - value) / 50.0
        logger.debug("Fear & Greed raw=%d  signal=%.3f", value, signal)
        return float(max(-1.0, min(1.0, signal)))
    except Exception as exc:
        logger.debug("Fear & Greed fetch failed: %s", exc)
        return 0.0

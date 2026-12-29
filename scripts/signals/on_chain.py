"""On-chain transaction volume signal via Glassnode free tier."""
import logging

logger = logging.getLogger(__name__)


def fetch_onchain_signal(symbol: str, api_key: str = "") -> float:
    """Fetch Glassnode on-chain transaction count signal (BTC only).

    Returns:
        Normalised signal in [-1.0, 1.0]: positive means above-average activity.
        0.0 if no api_key provided, symbol is not BTC, or on any error.
    """
    if not api_key:
        return 0.0

    base = symbol.split("/")[0].upper()
    if base != "BTC":
        return 0.0

    try:
        import httpx
        import numpy as np

        resp = httpx.get(
            "https://api.glassnode.com/v1/metrics/transactions/count",
            params={"a": "BTC", "api_key": api_key},
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return 0.0

        values = [row["v"] for row in data if "v" in row][-30:]
        if len(values) < 2:
            return 0.0

        last = float(values[-1])
        mean = float(np.mean(values))
        signal = float(max(-1.0, min(1.0, (last - mean) / (mean + 1e-9))))
        logger.debug("[%s] On-chain tx_count last=%.0f mean=%.0f signal=%.3f",
                     symbol, last, mean, signal)
        return signal
    except Exception as exc:
        logger.debug("On-chain fetch failed for %s: %s", symbol, exc)
        return 0.0

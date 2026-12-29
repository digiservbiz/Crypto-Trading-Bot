"""Multi-exchange arbitrage scanner — detects spread opportunities (alerts only, no execution)."""
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ArbitrageScanner:
    """Scans configured exchanges for arbitrage spread opportunities."""

    def __init__(self, config: Dict[str, Any]) -> None:
        arb_cfg = config.get("arbitrage", {})
        self._enabled: bool = arb_cfg.get("enabled", False)
        self._exchanges: List[str] = arb_cfg.get("exchanges", [])
        self._min_spread_pct: float = arb_cfg.get("min_spread_pct", 0.3)
        self._clients: Dict[str, Any] = {}

    def _get_client(self, exchange_name: str) -> Optional[Any]:
        if exchange_name not in self._clients:
            try:
                import ccxt
                cls = getattr(ccxt, exchange_name, None)
                if cls is None:
                    logger.debug("Unknown exchange: %s", exchange_name)
                    return None
                self._clients[exchange_name] = cls()
            except Exception as exc:
                logger.debug("Failed to init %s: %s", exchange_name, exc)
                return None
        return self._clients[exchange_name]

    def scan(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Scan configured exchanges for arbitrage in symbol.

        Returns:
            Dict with {buy_exchange, sell_exchange, spread_pct, buy_price, sell_price}
            if spread > min_spread_pct, else None.
            Returns None if fewer than 2 exchanges are configured.
        """
        if not self._enabled or len(self._exchanges) < 2:
            return None

        prices: Dict[str, Dict[str, float]] = {}

        for name in self._exchanges:
            client = self._get_client(name)
            if client is None:
                continue
            try:
                ticker = client.fetch_ticker(symbol)
                bid = ticker.get("bid")
                ask = ticker.get("ask")
                if bid and ask:
                    prices[name] = {"bid": float(bid), "ask": float(ask)}
            except Exception as exc:
                logger.debug("[%s] Ticker fetch failed for %s: %s", name, symbol, exc)

        if len(prices) < 2:
            return None

        # Find best ask (lowest — cheapest to buy) and best bid (highest — most to sell)
        best_ask_exchange = min(prices, key=lambda e: prices[e]["ask"])
        best_bid_exchange = max(prices, key=lambda e: prices[e]["bid"])

        if best_ask_exchange == best_bid_exchange:
            return None

        buy_price = prices[best_ask_exchange]["ask"]
        sell_price = prices[best_bid_exchange]["bid"]
        spread_pct = ((sell_price - buy_price) / buy_price) * 100

        if spread_pct >= self._min_spread_pct:
            opportunity = {
                "buy_exchange": best_ask_exchange,
                "sell_exchange": best_bid_exchange,
                "spread_pct": round(spread_pct, 4),
                "buy_price": buy_price,
                "sell_price": sell_price,
                "symbol": symbol,
            }
            logger.info(
                "Arbitrage opportunity: buy %s on %s @ %.4f, sell on %s @ %.4f, spread=%.3f%%",
                symbol, best_ask_exchange, buy_price, best_bid_exchange, sell_price, spread_pct
            )
            return opportunity

        return None

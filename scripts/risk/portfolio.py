"""Portfolio manager — correlation guard, Kelly criterion sizing, exposure cap."""
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

# BTC and ETH are highly correlated; block opening one if the other is large
_CORRELATED_PAIRS = [("BTC/USDT", "ETH/USDT"), ("BTCUSDT", "ETHUSDT")]


class PortfolioManager:
    """Manages position correlation and optimal sizing."""

    def __init__(self, config: Dict[str, Any]) -> None:
        risk_cfg = config.get("risk", {})
        self._correlation_block: bool = risk_cfg.get("correlation_block", True)
        self._max_total_exposure_pct: float = risk_cfg.get("max_total_exposure_pct", 60.0)

    def correlation_check(self, symbol: str, active_positions: Dict[str, Any]) -> bool:
        """Return True if it is safe to open a new position for symbol.

        Blocks adding ETH long if BTC is already above 50% of max position (and vice versa).
        """
        if not self._correlation_block:
            return True

        for pair in _CORRELATED_PAIRS:
            if symbol in pair:
                other = pair[0] if symbol == pair[1] else pair[1]
                pos = active_positions.get(other)
                if pos and pos.get("side") == "buy":
                    conc = pos.get("concentration_pct", 0.0)
                    if conc >= 0.5:
                        logger.info(
                            "Correlation block: %s long (%.0f%%) blocks new %s long",
                            other, conc * 100, symbol
                        )
                        return False
        return True

    @staticmethod
    def kelly_fraction(win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Compute half-Kelly fraction clamped to [0.01, 0.25].

        Args:
            win_rate: Fraction of winning trades (0-1).
            avg_win:  Average win amount (positive).
            avg_loss: Average loss amount (positive).

        Returns:
            Optimal position fraction in [0.01, 0.25].
        """
        try:
            if avg_win <= 0 or avg_loss <= 0:
                return 0.02
            full_kelly = (win_rate / avg_loss) - ((1 - win_rate) / avg_win)
            half_kelly = full_kelly / 2.0
            return float(max(0.01, min(0.25, half_kelly)))
        except Exception:
            return 0.02

    @staticmethod
    def total_exposure_pct(active_positions: Dict[str, Any], portfolio_value: float) -> float:
        """Sum of all position values / portfolio_value as a percentage."""
        if portfolio_value <= 0:
            return 0.0
        total_value = sum(
            pos.get("value_usdt", 0.0) for pos in active_positions.values()
            if isinstance(pos, dict)
        )
        return (total_value / portfolio_value) * 100.0

    def max_new_position_size(
        self,
        portfolio_value: float,
        existing_exposure: float,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
    ) -> float:
        """Return max fraction of portfolio_value to allocate to a new position.

        Combines Kelly fraction with the total exposure cap.
        """
        kelly = self.kelly_fraction(win_rate, avg_win, avg_loss)
        remaining_cap = max(0.0, (self._max_total_exposure_pct - existing_exposure) / 100.0)
        return float(min(kelly, remaining_cap))

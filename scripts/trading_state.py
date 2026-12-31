"""Persistent trading state: open positions, unreconciled orders, and the paper account.

Open positions are persisted so they keep their stops after a restart, and an
order with an unknown outcome keeps its symbol blocked across restarts until an
operator reconciles it. The equity peak and the day/week loss baselines are NOT
here: they belong to the CircuitBreaker (scripts/risk/circuit_breaker.py).

File layout (data/state/trading-state.json):
    {
      "positions": {"BTC/USDT": {"side": "buy", "amount": 0.01, "entry_price": 60000.0,
                                 "extreme_price": 61000.0, "signal_id": "ab12cd34",
                                 "client_order_id": "ctb...", "opened_at": 1760000000.0}},
      "unreconciled": {"ETH/USDT": {"side": "buy", "amount": 0.5, "client_order_id": "ctb...",
                                    "error": "...", "detected_at": 1760000000.0}},
      "paper_cash": 10000.0
    }

Writes are atomic (temp file + fsync + os.replace). An unreadable or malformed
file raises instead of silently starting fresh, because a fresh state would
forget open positions and unreconciled orders. To clear an unreconciled symbol
after checking the exchange by hand, stop the bot and delete its entry under
"unreconciled".
"""

import json
import math
import os
import time
from typing import Any, Dict, Iterable, Optional


class TradingStateError(RuntimeError):
    """The persisted trading state exists but cannot be read."""


class TradingStatePersistError(RuntimeError):
    """The trading state could not be written. The in-memory state is updated."""


def _empty_state() -> Dict[str, Any]:
    return {"positions": {}, "unreconciled": {}, "paper_cash": None}


def _finite_positive(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0)


def _validate(loaded: Any, path: str) -> Dict[str, Any]:
    if not isinstance(loaded, dict):
        raise TradingStateError(f"Trading state {path} is not a JSON object")
    state = _empty_state()
    state.update(loaded)
    if not isinstance(state["positions"], dict) or not isinstance(state["unreconciled"], dict):
        raise TradingStateError(f"Trading state {path}: positions/unreconciled must be objects")
    for symbol, pos in state["positions"].items():
        if (not isinstance(pos, dict) or pos.get("side") not in ("buy", "sell")
                or not _finite_positive(pos.get("amount"))
                or not _finite_positive(pos.get("entry_price"))
                or not _finite_positive(pos.get("extreme_price"))):
            raise TradingStateError(f"Trading state {path}: position {symbol!r} is malformed: {pos!r}")
    cash = state["paper_cash"]
    if cash is not None and (isinstance(cash, bool) or not isinstance(cash, (int, float))
                             or not math.isfinite(cash)):
        raise TradingStateError(f"Trading state {path}: paper_cash is malformed: {cash!r}")
    return state


class TradingState:
    def __init__(self, path: str) -> None:
        self.path = path
        self.data = self._load()

    # ---- persistence ----

    def _load(self) -> Dict[str, Any]:
        if not os.path.exists(self.path):
            return _empty_state()
        try:
            with open(self.path) as f:
                loaded = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise TradingStateError(
                f"Trading state {self.path} is unreadable ({exc}). Fix or restore it "
                f"before restarting — open positions and unreconciled orders live there."
            ) from exc
        return _validate(loaded, self.path)

    def save(self) -> None:
        """Atomic write.

        Raises:
            TradingStatePersistError: the write failed; the caller must stop
            opening new positions (a restart would not know about this change).
        """
        tmp = f"{self.path}.{os.getpid()}.tmp"
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(tmp, "w") as f:
                json.dump(self.data, f, indent=2, default=str)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except (OSError, TypeError, ValueError) as exc:
            raise TradingStatePersistError(f"could not write {self.path}: {exc}") from exc

    # ---- positions ----

    @property
    def positions(self) -> Dict[str, Dict[str, Any]]:
        return self.data["positions"]

    @property
    def unreconciled(self) -> Dict[str, Dict[str, Any]]:
        return self.data["unreconciled"]

    def open_position(
        self, symbol: str, side: str, amount: float, price: float,
        signal_id: str, client_order_id: Optional[str],
    ) -> None:
        self.positions[symbol] = {
            "side": side,
            "amount": amount,
            "entry_price": price,
            "extreme_price": price,
            "signal_id": signal_id,
            "client_order_id": client_order_id,
            "opened_at": time.time(),
        }
        self.save()

    def update_extreme(self, symbol: str, price: float) -> None:
        """Track the best price since entry (highest for a long, lowest for a short)."""
        pos = self.positions[symbol]
        better = price > pos["extreme_price"] if pos["side"] == "buy" else price < pos["extreme_price"]
        if better:
            pos["extreme_price"] = price
            self.save()

    def close_position(self, symbol: str) -> None:
        self.positions.pop(symbol, None)
        self.save()

    def mark_unreconciled(
        self, symbol: str, side: str, amount: float, client_order_id: str, error: str
    ) -> None:
        """Record an order whose outcome is unknown. The symbol stays blocked
        until an operator checks the exchange and removes this entry."""
        self.unreconciled[symbol] = {
            "side": side,
            "amount": amount,
            "client_order_id": client_order_id,
            "error": error,
            "detected_at": time.time(),
        }
        self.save()

    # ---- paper account (dry-run) ----

    def init_paper_cash(self, starting_cash: float) -> None:
        if self.data.get("paper_cash") is None:
            self.data["paper_cash"] = float(starting_cash)
            self.save()

    def paper_fill(self, side: str, amount: float, price: float) -> None:
        """Apply a simulated fill: buying spends cash, selling receives it.
        Persisted by the open_position/close_position call that follows."""
        notional = amount * price
        self.data["paper_cash"] += -notional if side == "buy" else notional

    def paper_equity(self, prices: Dict[str, float]) -> float:
        """Paper cash plus open positions at market. Raises ValueError if a
        position has no current price (never values it at a stale price)."""
        equity = float(self.data.get("paper_cash") or 0.0)
        for symbol, pos in self.positions.items():
            price = prices.get(symbol)
            if not _finite_positive(price):
                raise ValueError(f"no current price for open paper position {symbol}")
            value = pos["amount"] * price
            equity += value if pos["side"] == "buy" else -value
        return equity

    def risk_positions(self, prices: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
        """Open positions in the shape RiskAnalystAgent expects (keyed by symbol)."""
        return {
            symbol: {
                "side": pos["side"],
                "value": pos["amount"] * prices.get(symbol, pos["entry_price"]),
            }
            for symbol, pos in self.positions.items()
        }

    def blocked_symbols(self, symbols: Iterable[str]) -> set:
        return {s for s in symbols if s in self.unreconciled}

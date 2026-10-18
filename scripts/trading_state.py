"""Persistent trading state: open positions, P&L baselines, and the paper account.

Everything the circuit breakers depend on lives here so that a restart cannot
reset it: the equity peak, start-of-day and start-of-week equity, and the open
positions themselves (so they keep their trailing stops after a restart).

File layout (data/state/trading-state.json):
    {
      "positions": {"BTC/USDT": {"side": "buy", "amount": 0.01, "entry_price": 60000.0,
                                 "extreme_price": 61000.0, "signal_id": "ab12cd34",
                                 "client_order_id": "ctb...", "opened_at": 1760000000.0}},
      "unreconciled": {"ETH/USDT": {"side": "buy", "amount": 0.5, "client_order_id": "ctb...",
                                    "error": "...", "detected_at": 1760000000.0}},
      "paper_cash": 10000.0,
      "peak_equity": 10250.0,
      "day": {"date": "2026-10-18", "start_equity": 10100.0},
      "week": {"week": "2026-W42", "start_equity": 10000.0}
    }

Writes are atomic (temp file + os.replace). An unreadable file raises instead
of silently starting fresh, because a fresh state would forget open positions
and loss baselines.
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional


class TradingStateError(RuntimeError):
    """The persisted trading state exists but cannot be read."""


def _empty_state() -> Dict[str, Any]:
    return {
        "positions": {},
        "unreconciled": {},
        "paper_cash": None,
        "peak_equity": 0.0,
        "day": None,
        "week": None,
    }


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
                f"before restarting — open positions and loss baselines live there."
            ) from exc
        state = _empty_state()
        state.update(loaded)
        return state

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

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
        """Apply a simulated fill: buying spends cash, selling receives it."""
        notional = amount * price
        self.data["paper_cash"] += -notional if side == "buy" else notional

    def paper_equity(self, prices: Dict[str, float]) -> float:
        equity = float(self.data.get("paper_cash") or 0.0)
        for symbol, pos in self.positions.items():
            price = prices.get(symbol, pos["entry_price"])
            value = pos["amount"] * price
            equity += value if pos["side"] == "buy" else -value
        return equity

    # ---- P&L baselines ----

    def update_baselines(self, equity: float, now: Optional[datetime] = None) -> Dict[str, float]:
        """Roll day/week baselines when the UTC day/ISO week changes, track the
        equity peak, persist, and return the current P&L fractions."""
        now = now or datetime.now(timezone.utc)
        today = now.date().isoformat()
        year, week, _ = now.isocalendar()
        this_week = f"{year}-W{week:02d}"

        if not self.data.get("day") or self.data["day"]["date"] != today:
            self.data["day"] = {"date": today, "start_equity": equity}
        if not self.data.get("week") or self.data["week"]["week"] != this_week:
            self.data["week"] = {"week": this_week, "start_equity": equity}
        self.data["peak_equity"] = max(float(self.data.get("peak_equity") or 0.0), equity)
        self.save()

        day_start = self.data["day"]["start_equity"]
        week_start = self.data["week"]["start_equity"]
        return {
            "daily_pnl_pct": (equity - day_start) / day_start if day_start > 0 else 0.0,
            "weekly_pnl_pct": (equity - week_start) / week_start if week_start > 0 else 0.0,
            "portfolio_peak": self.data["peak_equity"],
            "start_of_day": day_start,
            "start_of_week": week_start,
        }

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

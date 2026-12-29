"""Circuit breaker — halts trading on excessive daily loss or drawdown."""
import json
import logging
import os
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_STATE_PATH = "data/circuit_breaker_state.json"


class CircuitBreaker:
    """Monitors daily P&L and rolling drawdown; halts trading when thresholds are exceeded."""

    def __init__(self, config: Dict[str, Any]) -> None:
        risk_cfg = config.get("risk", {})
        self._max_daily_loss_pct: float = risk_cfg.get("max_daily_loss_pct", 3.0)
        self._max_drawdown_pct: float = risk_cfg.get("max_drawdown_pct", 10.0)
        self._cooldown_hours: float = risk_cfg.get("cooldown_hours", 4.0)

        self._daily_loss_pct: float = 0.0
        self._drawdown_pct: float = 0.0
        self._peak_balance: float = 0.0
        self._halted: bool = False
        self._halt_reason: str = ""
        self._resume_at: Optional[datetime] = None

        self._load()

    # ------------------------------------------------------------------
    # Persistence

    def _load(self) -> None:
        try:
            with open(_STATE_PATH) as f:
                state = json.load(f)
            self._daily_loss_pct = state.get("daily_loss_pct", 0.0)
            self._drawdown_pct = state.get("drawdown_pct", 0.0)
            self._peak_balance = state.get("peak_balance", 0.0)
            self._halted = state.get("halted", False)
            self._halt_reason = state.get("reason", "")
            resume_str = state.get("resume_at")
            if resume_str:
                self._resume_at = datetime.fromisoformat(resume_str)
        except Exception:
            pass  # start fresh if file missing or corrupt

    def _save(self) -> None:
        try:
            os.makedirs(os.path.dirname(_STATE_PATH), exist_ok=True)
            with open(_STATE_PATH, "w") as f:
                json.dump({
                    "daily_loss_pct": self._daily_loss_pct,
                    "drawdown_pct": self._drawdown_pct,
                    "peak_balance": self._peak_balance,
                    "halted": self._halted,
                    "reason": self._halt_reason,
                    "resume_at": self._resume_at.isoformat() if self._resume_at else None,
                }, f, indent=2)
        except Exception as exc:
            logger.debug("Circuit breaker state save failed: %s", exc)

    # ------------------------------------------------------------------
    # Public API

    def update(self, pnl_pct: float) -> None:
        """Record a completed trade result (pnl_pct as a fraction, e.g. -0.02 = -2%)."""
        self._daily_loss_pct += pnl_pct * 100  # store as percentage points

        # Update drawdown from peak
        # We approximate drawdown from accumulated daily loss for simplicity
        if pnl_pct < 0:
            self._drawdown_pct += abs(pnl_pct) * 100
        else:
            self._drawdown_pct = max(0.0, self._drawdown_pct - pnl_pct * 100 * 0.5)

        # Check thresholds
        if not self._halted:
            if self._daily_loss_pct <= -self._max_daily_loss_pct:
                self._trip(f"Daily loss limit hit: {self._daily_loss_pct:.1f}%")
            elif self._drawdown_pct >= self._max_drawdown_pct:
                self._trip(f"Max drawdown hit: {self._drawdown_pct:.1f}%")

        self._save()

    def _trip(self, reason: str) -> None:
        self._halted = True
        self._halt_reason = reason
        self._resume_at = datetime.now(timezone.utc) + timedelta(hours=self._cooldown_hours)
        logger.warning("Circuit breaker TRIPPED: %s — resume at %s", reason, self._resume_at)

    def is_open(self) -> bool:
        """Return True if trading should be halted (circuit breaker is open/tripped)."""
        if not self._halted:
            return False
        # Auto-clear after cooldown
        if self._resume_at and datetime.now(timezone.utc) >= self._resume_at:
            logger.info("Circuit breaker cooldown expired — resuming trading")
            self._halted = False
            self._halt_reason = ""
            self._resume_at = None
            self._save()
            return False
        return True

    def status(self) -> Dict[str, Any]:
        return {
            "halted": self._halted,
            "reason": self._halt_reason,
            "resume_at": self._resume_at.isoformat() if self._resume_at else None,
            "daily_loss_pct": self._daily_loss_pct,
            "drawdown_pct": self._drawdown_pct,
        }

    def reset_daily(self) -> None:
        """Reset daily P&L counter — call at UTC midnight."""
        self._daily_loss_pct = 0.0
        self._save()
        logger.info("Circuit breaker daily loss counter reset")

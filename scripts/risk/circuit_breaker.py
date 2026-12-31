"""Circuit breaker — the single owner of the daily, weekly and drawdown breakers.

Everything is measured on TOTAL EQUITY (cash + open positions at market), never
on the free quote balance, which drops whenever cash moves into a position.

Semantics:
- Drawdown halt: equity falls ``max_drawdown_pct`` below the persisted peak.
  Latched until an operator runs ``python -m scripts.reset_circuit_breaker``.
- Daily halt: equity falls ``max_daily_loss_pct`` below the start-of-UTC-day
  equity. Latched for the rest of that UTC day.
- Weekly reduction (soft): equity falls ``max_weekly_loss_pct`` below the
  start-of-ISO-week equity. Halves position sizes for one week.
- Unreadable or invalid state file: fails closed (all entries halted) until
  the operator reset. The corrupt file is kept for inspection.
- A failed state write also halts entries until a later write succeeds,
  because a latch that is not on disk would be forgotten by a restart.

The peak, the day/week baselines and the latches are persisted atomically
(temp file + fsync + rename) so a restart cannot clear them.
"""

import json
import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Module-level so tests (and operators) can point it elsewhere.
STATE_PATH = "data/circuit_breaker_state.json"

DEFAULT_MAX_DAILY_LOSS_PCT = 3.0
DEFAULT_MAX_WEEKLY_LOSS_PCT = 5.0
DEFAULT_MAX_DRAWDOWN_PCT = 10.0
WEEKLY_REDUCTION_DURATION_S = 7 * 24 * 3600
_LOG_LIMIT = 50


class CircuitBreakerStateInvalid(ValueError):
    """The persisted state parsed as JSON but does not have the expected shape."""


def _empty_state() -> Dict[str, Any]:
    return {
        "peak_equity": 0.0,
        "day": None,        # {"date": "YYYY-MM-DD", "start_equity": float}
        "week": None,       # {"week": "YYYY-Www", "start_equity": float}
        "daily_pnl_pct": 0.0,
        "weekly_pnl_pct": 0.0,
        "drawdown_pct": 0.0,
        "drawdown_halt": None,          # {"reason": str, "triggered_at": float}
        "daily_halt_date": None,        # "YYYY-MM-DD"
        "weekly_reduction_until": 0.0,  # epoch seconds
        "log": [],
    }


def _validate(loaded: Any) -> Dict[str, Any]:
    """Merge a loaded file over the defaults, rejecting anything malformed."""
    if not isinstance(loaded, dict):
        raise CircuitBreakerStateInvalid(f"expected an object, got {type(loaded).__name__}")
    state = _empty_state()
    state.update(loaded)
    for key in ("peak_equity", "daily_pnl_pct", "weekly_pnl_pct", "drawdown_pct",
                "weekly_reduction_until"):
        value = state[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise CircuitBreakerStateInvalid(f"{key} must be a finite number, got {value!r}")
    for key, id_key in (("day", "date"), ("week", "week")):
        block = state[key]
        if block is None:
            continue
        if (not isinstance(block, dict) or not isinstance(block.get(id_key), str)
                or not isinstance(block.get("start_equity"), (int, float))
                or block["start_equity"] <= 0):
            raise CircuitBreakerStateInvalid(f"{key} baseline is malformed: {block!r}")
    halt = state["drawdown_halt"]
    if halt is not None and not (isinstance(halt, dict) and isinstance(halt.get("reason"), str)):
        raise CircuitBreakerStateInvalid(f"drawdown_halt is malformed: {halt!r}")
    if state["daily_halt_date"] is not None and not isinstance(state["daily_halt_date"], str):
        raise CircuitBreakerStateInvalid("daily_halt_date must be a date string or null")
    if not isinstance(state["log"], list):
        raise CircuitBreakerStateInvalid("log must be a list")
    return state


def _positive_fraction(risk_cfg: Dict[str, Any], key: str, default_pct: float) -> float:
    value = float(risk_cfg.get(key, default_pct))
    if not math.isfinite(value) or value <= 0 or value >= 100:
        raise ValueError(f"risk.{key} must be between 0 and 100 (percent), got {value!r}")
    return value / 100.0


class CircuitBreaker:
    """Equity-based, persisted, latching circuit breaker."""

    def __init__(self, config: Dict[str, Any], state_path: Optional[str] = None) -> None:
        risk_cfg = config.get("risk") or {}
        self._max_daily_loss = _positive_fraction(risk_cfg, "max_daily_loss_pct", DEFAULT_MAX_DAILY_LOSS_PCT)
        self._max_weekly_loss = _positive_fraction(risk_cfg, "max_weekly_loss_pct", DEFAULT_MAX_WEEKLY_LOSS_PCT)
        self._max_drawdown = _positive_fraction(risk_cfg, "max_drawdown_pct", DEFAULT_MAX_DRAWDOWN_PCT)
        self._path = state_path or STATE_PATH
        self._unreadable: Optional[str] = None     # reason, while the file can't be trusted
        self._persist_error: Optional[str] = None  # last save failure, cleared by a good save
        self._state = self._load()

    # ------------------------------------------------------------------
    # Persistence

    def _load(self) -> Dict[str, Any]:
        if not os.path.exists(self._path):
            return _empty_state()
        try:
            with open(self._path) as f:
                return _validate(json.load(f))
        except (OSError, json.JSONDecodeError, CircuitBreakerStateInvalid) as exc:
            self._unreadable = f"{self._path}: {exc}"
            logger.critical(
                "Circuit breaker state %s is unreadable (%s) — ALL entries halted until "
                "`python -m scripts.reset_circuit_breaker` is run", self._path, exc,
            )
            return _empty_state()

    def _save(self) -> None:
        """Atomic write. Never overwrites an unreadable file (kept for inspection)."""
        if self._unreadable:
            return
        tmp = f"{self._path}.{os.getpid()}.tmp"
        try:
            os.makedirs(os.path.dirname(self._path) or ".", exist_ok=True)
            with open(tmp, "w") as f:
                json.dump(self._state, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._path)
            self._persist_error = None
        except OSError as exc:
            self._persist_error = str(exc)
            logger.critical("Circuit breaker state could not be saved (%s) — entries halted", exc)

    def _log_event(self, reason: str, now_ts: float) -> None:
        self._state["log"] = (self._state["log"] + [{"reason": reason, "timestamp": now_ts}])[-_LOG_LIMIT:]

    # ------------------------------------------------------------------
    # Evaluation

    def _latch(self, daily_pnl_pct: float, weekly_pnl_pct: float, equity: float,
               peak: float, now: datetime) -> None:
        """Record the observation and latch any breaker it trips (no save)."""
        now_ts = now.timestamp()
        today = now.date().isoformat()
        drawdown = (equity - peak) / peak if peak > 0 else 0.0
        self._state.update({
            "daily_pnl_pct": daily_pnl_pct,
            "weekly_pnl_pct": weekly_pnl_pct,
            "drawdown_pct": drawdown,
        })

        if drawdown <= -self._max_drawdown and not self._state["drawdown_halt"]:
            reason = (f"MAX_DRAWDOWN_HALT: {drawdown * 100:.2f}% below peak {peak:.2f} "
                      f"(limit {self._max_drawdown * 100:.1f}%)")
            self._state["drawdown_halt"] = {"reason": reason, "triggered_at": now_ts}
            self._log_event(reason, now_ts)
            logger.warning("%s — latched until manual reset", reason)

        if daily_pnl_pct <= -self._max_daily_loss and self._state["daily_halt_date"] != today:
            reason = (f"DAILY_LOSS_HALT: {daily_pnl_pct * 100:.2f}% today "
                      f"(limit {self._max_daily_loss * 100:.1f}%)")
            self._state["daily_halt_date"] = today
            self._log_event(reason, now_ts)
            logger.warning("%s — halted until next UTC day", reason)

        if (weekly_pnl_pct <= -self._max_weekly_loss
                and now_ts >= self._state["weekly_reduction_until"]):
            self._state["weekly_reduction_until"] = now_ts + WEEKLY_REDUCTION_DURATION_S
            reason = (f"WEEKLY_REDUCTION: {weekly_pnl_pct * 100:.2f}% this week "
                      f"(limit {self._max_weekly_loss * 100:.1f}%)")
            self._log_event(reason, now_ts)
            logger.warning("%s — 50%% size reduction for one week", reason)

    def update_equity(self, equity: float, now: Optional[datetime] = None) -> Dict[str, float]:
        """Feed this cycle's total equity: roll day/week baselines, track the
        peak, latch breakers, persist, and return the P&L fractions.

        Raises:
            ValueError: equity is not a positive finite number (the caller must
            skip the cycle rather than trade on bad account data).
        """
        if isinstance(equity, bool) or not isinstance(equity, (int, float)) or not math.isfinite(equity) or equity <= 0:
            raise ValueError(f"equity must be a positive finite number, got {equity!r}")
        now = now or datetime.now(timezone.utc)
        if self._unreadable:
            return {"daily_pnl_pct": 0.0, "weekly_pnl_pct": 0.0, "portfolio_peak": equity,
                    "drawdown_pct": 0.0}

        today = now.date().isoformat()
        year, week, _ = now.isocalendar()
        this_week = f"{year}-W{week:02d}"
        if not self._state["day"] or self._state["day"]["date"] != today:
            self._state["day"] = {"date": today, "start_equity": equity}
        if not self._state["week"] or self._state["week"]["week"] != this_week:
            self._state["week"] = {"week": this_week, "start_equity": equity}
        self._state["peak_equity"] = max(self._state["peak_equity"], equity)

        day_start = self._state["day"]["start_equity"]
        week_start = self._state["week"]["start_equity"]
        daily = (equity - day_start) / day_start
        weekly = (equity - week_start) / week_start
        peak = self._state["peak_equity"]
        self._latch(daily, weekly, equity, peak, now)
        self._save()
        return {
            "daily_pnl_pct": daily,
            "weekly_pnl_pct": weekly,
            "portfolio_peak": peak,
            "drawdown_pct": self._state["drawdown_pct"],
        }

    def check(self, daily_pnl_pct: float, weekly_pnl_pct: float, equity: float,
              portfolio_peak: float, now: Optional[datetime] = None) -> Tuple[Optional[str], List[str]]:
        """Latch on the given observation, then return (hard_reason, soft_breakers).

        Used by the risk analyst per signal. The peak used (and persisted) is
        the larger of the caller's and the stored one, so a caller with a reset
        peak cannot hide a drawdown.
        """
        now = now or datetime.now(timezone.utc)
        values = (float(daily_pnl_pct), float(weekly_pnl_pct), float(equity), float(portfolio_peak))
        if not all(math.isfinite(v) for v in values) or float(equity) <= 0:
            raise ValueError(f"circuit breaker inputs must be finite with positive equity: {values!r}")
        if not self._unreadable:
            peak = max(float(portfolio_peak), float(equity), self._state["peak_equity"])
            self._state["peak_equity"] = peak
            self._latch(float(daily_pnl_pct), float(weekly_pnl_pct), float(equity), peak, now)
            self._save()
        return self.hard_halt_reason(now), self.soft_breakers(now)

    def hard_halt_reason(self, now: Optional[datetime] = None) -> Optional[str]:
        """Reason all new entries are halted, or None."""
        now = now or datetime.now(timezone.utc)
        if self._unreadable:
            return f"STATE_UNREADABLE: circuit breaker state unreadable ({self._unreadable}) — manual reset required"
        if self._persist_error:
            return f"STATE_PERSIST_FAILED: circuit breaker state not saved ({self._persist_error})"
        if self._state["drawdown_halt"]:
            return self._state["drawdown_halt"]["reason"]
        if self._state["daily_halt_date"] == now.date().isoformat():
            return "DAILY_LOSS_HALT: daily loss limit hit — halted until next UTC day"
        return None

    def soft_breakers(self, now: Optional[datetime] = None) -> List[str]:
        """Active size reductions (names understood by the risk analyst)."""
        now = now or datetime.now(timezone.utc)
        if now.timestamp() < self._state["weekly_reduction_until"]:
            return ["WEEKLY_REDUCTION"]
        return []

    def is_open(self, now: Optional[datetime] = None) -> bool:
        """True if new entries must not be opened (breaker tripped)."""
        return self.hard_halt_reason(now) is not None

    def status(self, now: Optional[datetime] = None) -> Dict[str, Any]:
        now = now or datetime.now(timezone.utc)
        reason = self.hard_halt_reason(now)
        resume_at: Optional[str] = None
        if reason and reason.startswith("DAILY_LOSS_HALT"):
            next_day = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), timezone.utc)
            resume_at = next_day.isoformat()
        elif reason:
            resume_at = "manual reset required"
        return {
            "halted": reason is not None,
            "reason": reason or "",
            "resume_at": resume_at,
            "daily_loss_halt": self._state["daily_halt_date"] == now.date().isoformat(),
            "weekly_reduction": bool(self.soft_breakers(now)),
            "max_drawdown_halt": bool(self._state["drawdown_halt"]),
            "state_unreadable": bool(self._unreadable),
            "daily_pnl_pct": self._state["daily_pnl_pct"],
            "weekly_pnl_pct": self._state["weekly_pnl_pct"],
            "drawdown_pct": self._state["drawdown_pct"],
            "peak_equity": self._state["peak_equity"],
            "log": list(self._state["log"]),
        }

    # ------------------------------------------------------------------
    # Manual operator action

    def reset_drawdown_halt(self, operator: str, now: Optional[datetime] = None) -> None:
        """Clear a latched drawdown halt or an unreadable-state lock.

        The peak is cleared too, so drawdown is measured from the equity seen
        after the reset; otherwise the next cycle would re-latch at once.
        Day/week baselines and the daily/weekly latches are kept (an
        unreadable file loses them; the daily halt is then re-armed for today
        as a precaution).
        """
        if not operator or not operator.strip():
            raise ValueError("operator name is required for a circuit breaker reset")
        now = now or datetime.now(timezone.utc)
        if self._unreadable:
            if os.path.exists(self._path):
                backup = f"{self._path}.corrupt.{int(time.time())}"
                os.replace(self._path, backup)
                logger.warning("Unreadable circuit breaker state moved to %s", backup)
            self._state = _empty_state()
            self._state["daily_halt_date"] = now.date().isoformat()
            self._unreadable = None
        self._state["drawdown_halt"] = None
        self._state["peak_equity"] = 0.0
        self._log_event(f"MANUAL_RESET by {operator.strip()}", now.timestamp())
        self._save()
        if self._persist_error:
            raise OSError(f"reset could not be saved: {self._persist_error}")
        logger.warning("Circuit breaker drawdown halt manually reset by %s", operator)

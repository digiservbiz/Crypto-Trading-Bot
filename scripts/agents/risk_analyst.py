"""Risk gating agent — the blocking gate before any broker execution.

The RiskAnalystAgent is the last line of defense before any trade is executed.
It evaluates every SignalProposal against VaR/CVaR thresholds, Kelly criterion
position sizing, Sharpe ratio requirements, and all circuit breakers.

A RiskDecision with decision == "approve" is the ONLY authorization for broker execution.
Any trade attempted without this authorization is a critical policy violation.

Pipeline position: trading-strategist → risk-analyst → broker (ONLY if approved)
"""

from typing import Dict, Optional, Any, List, Tuple
import json
import logging
import math
import os
import time
import numpy as np
import pandas as pd

from scripts.agents.base_agent import (
    BaseAgent, AgentRole, SignalProposal, RiskDecision
)
from scripts.risk.circuit_breaker import CircuitBreaker


logger = logging.getLogger(__name__)

# Risk-analyst telemetry (correlation, last decision). The daily, weekly and
# drawdown latches live in the shared CircuitBreaker's own state file.
RISK_MEMORY_PATH = "data/memory/trading-risk.json"

# Risk thresholds
VAR_THRESHOLD = 0.02        # VaR must be <= 2% of portfolio
CVAR_THRESHOLD = 0.03       # CVaR must be <= 3% of portfolio
SHARPE_FULL_SIZE = 1.5      # Sharpe above this → full size
SHARPE_HALF_SIZE = 1.0      # Sharpe above this → 50% size; below → reject
CORRELATION_THRESHOLD = 0.85     # Max pairwise correlation
CONCENTRATION_LIMIT = 0.10       # Max single-asset portfolio concentration
VOLATILITY_SPIKE_RATIO = 2.0     # ATR ratio triggering size reduction
KELLY_FRACTION = 0.25            # Quarter-Kelly for safety
DEFAULT_VAR_HORIZON_HOURS = 24   # VaR/CVaR measured over a one-day holding period

# Bars per year for each supported candle timeframe (crypto trades 24/7)
_TIMEFRAME_SECONDS = {"m": 60, "h": 3600, "d": 86400, "w": 604800}

# Soft breakers shrink the size; every other breaker rejects the signal.
SOFT_BREAKER_MULTIPLIERS = {"WEEKLY_REDUCTION": 0.5, "VIX_SPIKE": 0.25}


def _bars_per_year(timeframe: str) -> float:
    """Convert a ccxt timeframe string ("5m", "1h", "1d") to bars per year."""
    try:
        unit = timeframe[-1]
        seconds = int(timeframe[:-1]) * _TIMEFRAME_SECONDS[unit]
        return 365 * 86400 / seconds
    except (KeyError, ValueError, IndexError):
        return 365 * 288  # assume 5-minute bars


def _base_asset(symbol: str) -> str:
    return symbol.split("/")[0]


class RiskAnalystAgent(BaseAgent):
    """Blocking gate agent that evaluates every trade signal before execution.

    Computes VaR, CVaR, Kelly criterion, Sharpe ratio, and enforces all
    circuit breakers. Returns a RiskDecision with approve/reject and
    the approved adjusted position size.

    INVARIANT: A trade MUST NOT be executed without an approved RiskDecision.
    """

    def __init__(
        self, config: Dict[str, Any], circuit_breaker: Optional[CircuitBreaker] = None
    ) -> None:
        """Initialize the RiskAnalystAgent.

        Args:
            config: Full bot configuration dictionary.
            circuit_breaker: The process-wide CircuitBreaker. The bot passes its
                single instance so the loop and this gate share one latch state;
                a fresh one (same state file) is created when omitted.
        """
        super().__init__(AgentRole.RISK_ANALYST, config)
        self._bars_per_year = _bars_per_year(config.get("data", {}).get("timeframe", "5m"))
        horizon_hours = (config.get("risk") or {}).get("var_horizon_hours", DEFAULT_VAR_HORIZON_HOURS)
        self._var_horizon_bars = max(1.0, self._bars_per_year / (365 * 24) * horizon_hours)
        self._circuit_breaker = circuit_breaker or CircuitBreaker(config)
        self._state = self._load_state()

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._circuit_breaker

    def evaluate(
        self,
        signal_proposal: SignalProposal,
        portfolio_state: Dict[str, Any],
        df: pd.DataFrame,
    ) -> RiskDecision:
        """Evaluate a signal proposal and return a risk decision.

        This is the primary method. It runs all checks in order:
        1. Circuit breakers (hard stops; soft breakers recorded for sizing)
        2. Directional Sharpe ratio
        3. Kelly criterion sizing (no edge → reject)
        4. Soft breaker size reductions and the Sharpe gate
        5. Concentration headroom and the 10% cap
        6. VaR/CVaR on total exposure over the holding horizon

        Args:
            signal_proposal: The SignalProposal from trading-strategist.
            portfolio_state: Dict with keys: balance, positions, daily_pnl,
                weekly_pnl, portfolio_peak, open_positions.
            df: OHLCV DataFrame for historical simulation.

        Returns:
            RiskDecision with decision, adjusted size, and all risk metrics.
        """
        if signal_proposal is None:
            return self._reject_decision("", True, "NULL_SIGNAL: No signal proposal provided")

        signal_id = signal_proposal.signal_id

        try:
            # ---- Extract portfolio state ----
            balance = float(portfolio_state.get("balance", 0.0))
            daily_pnl_pct = float(portfolio_state.get("daily_pnl_pct", 0.0))
            weekly_pnl_pct = float(portfolio_state.get("weekly_pnl_pct", 0.0))
            portfolio_peak = float(portfolio_state.get("portfolio_peak", balance))
            open_positions = portfolio_state.get("open_positions", {})
            atr_ratio = float(portfolio_state.get("atr_ratio", 1.0))
            correlations = portfolio_state.get("correlations")

            if balance <= 0:
                return self._reject_decision(
                    signal_id, True, "INVALID_BALANCE: Portfolio balance is zero or negative"
                )

            # ---- Step 1: Circuit breakers ----
            hard_reason, soft_breakers = self._check_circuit_breakers(
                daily_pnl_pct=daily_pnl_pct,
                weekly_pnl_pct=weekly_pnl_pct,
                balance=balance,
                portfolio_peak=portfolio_peak,
                signal_proposal=signal_proposal,
                open_positions=open_positions,
                atr_ratio=atr_ratio,
                correlations=correlations,
            )

            if hard_reason is not None:
                self._update_state({"last_rejection": hard_reason, "last_check": time.time()})
                return self._reject_decision(signal_id, True, hard_reason)

            # ---- Step 2: Per-bar returns ----
            returns = self._compute_returns(df)
            var_95 = cvar_95 = 0.0  # computed on the final size in Step 8

            # ---- Step 3: Compute Sharpe ratio (in the direction of the trade) ----
            directional = returns if signal_proposal.side == "buy" else -returns
            sharpe = self._compute_sharpe(directional)

            # ---- Step 4: Kelly criterion position sizing ----
            kelly_size = self._kelly_position(
                signal_proposal.confidence, sharpe, signal_proposal.size_pct
            )
            if kelly_size <= 0.0:
                reason = (
                    f"NEGATIVE_EDGE: Kelly fraction <= 0 "
                    f"(confidence={signal_proposal.confidence:.3f}, sharpe={sharpe:.3f})"
                )
                self.log_decision(reason, level="warning")
                return self._full_decision(
                    signal_id, "reject", 0.0, var_95, cvar_95, sharpe, False, reason
                )

            # ---- Step 5: Apply every active soft circuit breaker to size ----
            adjusted_size = kelly_size
            for breaker in soft_breakers:
                adjusted_size *= SOFT_BREAKER_MULTIPLIERS[breaker]
                self.log_decision(
                    f"{breaker} active — size multiplied by "
                    f"{SOFT_BREAKER_MULTIPLIERS[breaker]} to {adjusted_size:.4f}"
                )

            # ---- Step 6: Sharpe gate ----
            if sharpe < SHARPE_HALF_SIZE:
                reason = f"SHARPE_TOO_LOW: Sharpe {sharpe:.3f} < {SHARPE_HALF_SIZE}"
                self.log_decision(reason, level="warning")
                return self._full_decision(
                    signal_id, "reject", 0.0, var_95, cvar_95, sharpe,
                    True, reason
                )

            # Sharpe between 1.0 and 1.5 → half size
            if sharpe < SHARPE_FULL_SIZE:
                adjusted_size *= 0.5
                self.log_decision(
                    f"Sharpe {sharpe:.3f} in [1.0,1.5] — size halved to {adjusted_size:.4f}"
                )

            # ---- Step 7: Concentration headroom and final cap ----
            headroom = CONCENTRATION_LIMIT - self._asset_concentration(
                signal_proposal.symbol, open_positions, balance
            )
            adjusted_size = min(adjusted_size, headroom, CONCENTRATION_LIMIT)
            if adjusted_size <= 0.0:
                reason = "CONCENTRATION_LIMIT: no headroom left for this asset"
                self.log_decision(reason, level="warning")
                return self._reject_decision(signal_id, True, reason)

            # ---- Step 8: VaR / CVaR on total exposure over the holding horizon ----
            # Existing positions are added at full weight (assumes they move
            # together with this asset) — conservative for a crypto book.
            existing = sum(
                abs(float(m.get("value", 0.0))) for m in (open_positions or {}).values()
                if isinstance(m, dict)
            ) / balance
            exposure = existing + adjusted_size
            var_95 = self._compute_var(returns, exposure * balance, balance)
            cvar_95 = self._compute_cvar(returns, exposure * balance, balance)

            if var_95 > VAR_THRESHOLD:
                reason = f"VAR_EXCEEDED: VaR {var_95:.4f} > threshold {VAR_THRESHOLD} (exposure {exposure:.3f})"
                self.log_decision(reason, level="warning")
                return self._full_decision(
                    signal_id, "reject", 0.0, var_95, cvar_95, sharpe, True, reason
                )
            if cvar_95 > CVAR_THRESHOLD:
                reason = f"CVAR_EXCEEDED: CVaR {cvar_95:.4f} > threshold {CVAR_THRESHOLD} (exposure {exposure:.3f})"
                self.log_decision(reason, level="warning")
                return self._full_decision(
                    signal_id, "reject", 0.0, var_95, cvar_95, sharpe, True, reason
                )

            self.log_decision(
                f"APPROVED signal_id={signal_id} | "
                f"VaR={var_95:.4f} CVaR={cvar_95:.4f} Sharpe={sharpe:.3f} | "
                f"Size={adjusted_size:.4f}"
            )

            self._update_state({
                "last_approval": signal_id,
                "last_check": time.time(),
                "last_var": var_95,
                "last_sharpe": sharpe,
            })

            return self._full_decision(
                signal_id, "approve", adjusted_size, var_95, cvar_95, sharpe,
                False, None
            )

        except Exception as exc:
            self.log_decision(
                f"Risk evaluation error: {exc} — defaulting to reject", level="error"
            )
            return self._reject_decision(signal_id, True, f"EVALUATION_ERROR: {exc}")

    def _check_circuit_breakers(
        self,
        daily_pnl_pct: float,
        weekly_pnl_pct: float,
        balance: float,
        portfolio_peak: float,
        signal_proposal: SignalProposal,
        open_positions: Dict[str, Any],
        atr_ratio: float,
        correlations: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Tuple[Optional[str], List[str]]:
        """Check all circuit breakers.

        Daily loss, weekly reduction and drawdown are owned by the shared
        CircuitBreaker, which latches and persists them (drawdown until a
        manual reset, daily until the next UTC day, weekly for one week).
        Correlation, concentration and the volatility spike are evaluated here.

        Returns:
            (hard_reason, soft_breakers). hard_reason is None when no hard
            breaker fired; soft_breakers lists every active size reduction.
        """
        if self._state.get("state_unreadable"):
            return "STATE_UNREADABLE: risk state file could not be read — manual reset required", []

        hard, cb_soft = self._circuit_breaker.check(
            daily_pnl_pct, weekly_pnl_pct, balance, portfolio_peak
        )
        if hard is not None:
            self.log_decision(hard, level="warning")
            return hard, []

        # CB3: Correlation spike — reject a position highly correlated with a holding.
        # With per-pair correlations, only the candidate vs. held symbols count;
        # otherwise fall back to the portfolio-wide maximum.
        if open_positions:
            held = [s for s in open_positions if s != signal_proposal.symbol]
            if correlations is not None:
                row = correlations.get(signal_proposal.symbol, {})
                pairs = {s: row.get(s, 0.0) for s in held}
                worst = max(pairs, key=pairs.get) if pairs else None
                max_corr = pairs[worst] if worst else 0.0
                detail = f"with {worst}" if worst else ""
            else:
                max_corr = self._state.get("max_pairwise_correlation", 0.0)
                detail = "portfolio max"
            if max_corr > CORRELATION_THRESHOLD:
                reason = (
                    f"CORRELATION_SPIKE: correlation {max_corr:.3f} {detail} "
                    f"> {CORRELATION_THRESHOLD}"
                )
                self.log_decision(reason, level="warning")
                return reason, []

        # CB6: Concentration limit — no further increase once at the limit
        concentration = self._asset_concentration(signal_proposal.symbol, open_positions, balance)
        if concentration >= CONCENTRATION_LIMIT:
            reason = (
                f"CONCENTRATION_LIMIT: {_base_asset(signal_proposal.symbol)} already at "
                f"{concentration*100:.1f}% of portfolio"
            )
            self.log_decision(reason, level="warning")
            return reason, []

        # CB2: Weekly reduction (soft, latched for one week by the CircuitBreaker)
        soft: List[str] = [name for name in cb_soft if name in SOFT_BREAKER_MULTIPLIERS]

        # CB5: Volatility spike (soft)
        if atr_ratio > VOLATILITY_SPIKE_RATIO:
            self.log_decision(
                f"VIX_SPIKE: ATR ratio {atr_ratio:.2f} > {VOLATILITY_SPIKE_RATIO} — 75% size reduction",
                level="warning",
            )
            soft.append("VIX_SPIKE")

        return None, soft

    @staticmethod
    def _asset_concentration(
        symbol: str, open_positions: Dict[str, Any], balance: float
    ) -> float:
        """Fraction of equity already held in the signal's base asset.

        open_positions is keyed by full symbol ("BTC/USDT") with a "value" in
        quote currency; legacy entries with only "concentration_pct" are honoured.
        """
        if not open_positions or balance <= 0:
            return 0.0
        asset = _base_asset(symbol)
        total = 0.0
        for sym, meta in open_positions.items():
            if _base_asset(sym) != asset or not isinstance(meta, dict):
                continue
            if "value" in meta:
                total += abs(float(meta["value"])) / balance
            else:
                total += float(meta.get("concentration_pct", 0.0))
        return total

    def _compute_returns(self, df: pd.DataFrame) -> np.ndarray:
        """Extract daily-equivalent returns from OHLCV data."""
        if df is None or len(df) < 2:
            return np.array([-0.01, 0.0, 0.01])  # Minimal fallback
        close = df["close"].values.astype(float)
        returns = np.diff(close) / close[:-1]
        return returns[np.isfinite(returns)]

    def _compute_var(
        self, returns: np.ndarray, position_value: float, portfolio_value: float
    ) -> float:
        """Compute 95% Value at Risk over the holding horizon.

        Historical per-bar 5th-percentile loss, scaled to the horizon
        (default one day) by sqrt(time). Returned as a fraction of portfolio value.
        """
        if len(returns) < 10:
            return 0.02  # Conservative default
        horizon = math.sqrt(self._var_horizon_bars)
        var_return = max(0.0, -float(np.percentile(returns, 5))) * horizon
        var_amount = var_return * position_value
        return var_amount / portfolio_value if portfolio_value > 0 else 0.02

    def _compute_cvar(
        self, returns: np.ndarray, position_value: float, portfolio_value: float
    ) -> float:
        """Compute 95% Conditional VaR (Expected Shortfall) over the holding horizon.

        Mean of the worst 5% per-bar returns, scaled by sqrt(horizon bars).
        Returned as a fraction of portfolio value.
        """
        if len(returns) < 10:
            return 0.03  # Conservative default
        if portfolio_value <= 0:
            return 0.03
        horizon = math.sqrt(self._var_horizon_bars)
        threshold = float(np.percentile(returns, 5))
        tail_returns = returns[returns <= threshold]
        cvar_return = max(0.0, -float(np.mean(tail_returns))) * horizon
        return cvar_return * position_value / portfolio_value

    def _compute_sharpe(self, returns: np.ndarray, risk_free_rate: float = 0.05) -> float:
        """Compute an annualized Sharpe ratio from per-bar returns.

        Uses the most recent 30 bars, the per-bar risk-free rate, and the
        configured timeframe to annualize.
        """
        if len(returns) < 5:
            return 1.0  # Neutral default
        window = returns[-min(30, len(returns)):]
        mean_ret = float(np.mean(window))
        std_ret = float(np.std(window, ddof=1))
        if std_ret == 0:
            return 0.0
        per_bar_rf = risk_free_rate / self._bars_per_year
        sharpe = (mean_ret - per_bar_rf) / std_ret * math.sqrt(self._bars_per_year)
        return float(np.clip(sharpe, -10.0, 10.0))

    def _kelly_position(
        self, win_prob: float, sharpe: float, proposed_size: float
    ) -> float:
        """Compute Kelly criterion position size.

        Uses quarter-Kelly for conservatism.

        Args:
            win_prob: Estimated probability of winning trade (signal confidence).
            sharpe: Current Sharpe ratio (used to estimate win/loss ratio).
            proposed_size: The size originally proposed by the strategist.

        Returns:
            Kelly-adjusted position size as fraction of portfolio (0.0 = no edge).
        """
        p = max(0.01, min(0.99, win_prob))
        q = 1.0 - p
        # Estimate b (win/loss ratio) from Sharpe; rough approximation
        b = max(0.1, 1.0 + sharpe * 0.5)
        kelly_full = (p * b - q) / b
        if kelly_full <= 0.0:
            return 0.0  # No edge — caller rejects
        kelly_quarter = KELLY_FRACTION * kelly_full
        return min(kelly_quarter, proposed_size)

    @staticmethod
    def _default_state() -> Dict[str, Any]:
        return {"max_pairwise_correlation": 0.0}

    def _load_state(self) -> Dict[str, Any]:
        """Load the risk-analyst telemetry file.

        A missing file means a first run. An unreadable or malformed file fails
        closed (every signal rejected with STATE_UNREADABLE) until the operator
        reset, which moves it aside; it is never silently overwritten.
        """
        if not os.path.exists(RISK_MEMORY_PATH):
            return self._default_state()
        try:
            with open(RISK_MEMORY_PATH, "r") as f:
                loaded = json.load(f)
            if not isinstance(loaded, dict):
                raise ValueError(f"expected an object, got {type(loaded).__name__}")
            corr = loaded.get("max_pairwise_correlation", 0.0)
            if isinstance(corr, bool) or not isinstance(corr, (int, float)) or not math.isfinite(corr):
                raise ValueError(f"max_pairwise_correlation is not a finite number: {corr!r}")
            state = self._default_state()
            state.update(loaded)
            return state
        except (OSError, ValueError) as exc:  # json.JSONDecodeError is a ValueError
            logger.critical(
                "Risk state %s is unreadable (%s) — refusing to trade until "
                "`python -m scripts.reset_circuit_breaker` is run", RISK_MEMORY_PATH, exc,
            )
            return {"state_unreadable": True}

    def _save_state(self) -> None:
        """Persist telemetry atomically (temp file + fsync + rename)."""
        if self._state.get("state_unreadable"):
            return  # keep the unreadable file for inspection
        tmp_path = f"{RISK_MEMORY_PATH}.{os.getpid()}.tmp"
        try:
            os.makedirs(os.path.dirname(RISK_MEMORY_PATH) or ".", exist_ok=True)
            with open(tmp_path, "w") as f:
                json.dump(self._state, f, indent=2, default=str)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, RISK_MEMORY_PATH)
        except OSError as exc:
            logger.error("Could not save risk telemetry: %s", exc)

    def reset_drawdown_halt(self, operator: str) -> None:
        """Manual operator action: clear the CircuitBreaker's drawdown halt or
        unreadable-state lock, and an unreadable telemetry file (moved aside)."""
        self._circuit_breaker.reset_drawdown_halt(operator)
        if self._state.get("state_unreadable"):
            if os.path.exists(RISK_MEMORY_PATH):
                backup = f"{RISK_MEMORY_PATH}.corrupt.{int(time.time())}"
                os.replace(RISK_MEMORY_PATH, backup)
                logger.warning("Unreadable risk telemetry moved to %s", backup)
            self._state = self._default_state()
            self._save_state()

    def _update_state(self, updates: Dict[str, Any]) -> None:
        """Update and persist state."""
        self._state.update(updates)
        self._save_state()

    def _reject_decision(
        self,
        signal_id: str,
        cb_triggered: bool,
        reason: str,
    ) -> RiskDecision:
        """Create a rejection RiskDecision."""
        self.log_decision(f"REJECTED signal_id={signal_id}: {reason}", level="warning")
        return RiskDecision(
            signal_id=signal_id,
            decision="reject",
            adjusted_size_pct=0.0,
            var_95=0.0,
            cvar_95=0.0,
            sharpe_ratio=0.0,
            circuit_breaker_triggered=cb_triggered,
            circuit_breaker_reason=reason,
        )

    def _full_decision(
        self,
        signal_id: str,
        decision: str,
        adjusted_size: float,
        var_95: float,
        cvar_95: float,
        sharpe: float,
        cb_triggered: bool,
        cb_reason: Optional[str],
    ) -> RiskDecision:
        """Create a complete RiskDecision with all metrics."""
        return RiskDecision(
            signal_id=signal_id,
            decision=decision,
            adjusted_size_pct=round(adjusted_size, 4),
            var_95=round(var_95, 4),
            cvar_95=round(cvar_95, 4),
            sharpe_ratio=round(sharpe, 4),
            circuit_breaker_triggered=cb_triggered,
            circuit_breaker_reason=cb_reason,
        )

    def get_risk_state(self) -> Dict[str, Any]:
        """Return risk telemetry plus the CircuitBreaker status for monitoring."""
        state = dict(self._state)
        state["circuit_breaker"] = self._circuit_breaker.status()
        return state

    def update_correlation(self, max_correlation: float) -> None:
        """Update the maximum pairwise correlation in state.

        Called by orchestrator after computing portfolio correlations.

        Args:
            max_correlation: Current maximum pairwise correlation between holdings.
        """
        self._update_state({"max_pairwise_correlation": max_correlation})

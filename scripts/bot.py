"""Main trading bot loop with ruflo multi-agent orchestration.

This module runs the primary live trading loop. It uses the TradingOrchestrator
to coordinate the full agent pipeline:
    market-analyst → trading-strategist → risk-analyst → broker

CRITICAL: The broker is ONLY invoked when the risk-analyst returns a
RiskDecision with decision == "approve" and circuit_breaker_triggered == False.
No trade is ever executed without this authorization.

Architecture:
    - Streamlit UI for monitoring
    - Prometheus metrics for observability
    - Telegram notifications for alerts
    - Agent pipeline for all trading decisions
"""

import itertools
import time
import logging
import json
import math
import os
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from prometheus_client import Gauge, Counter
from datetime import datetime, timezone

# Graceful torch import (not needed for core bot loop)
try:
    import torch  # noqa: F401
except ImportError:
    torch = None  # type: ignore

from scripts.inference.ai_engine import AIEngine
from scripts.exchange import (
    Exchange, ExchangeDataError, OrderRejectedError, OrderStatusUnknownError,
    new_client_order_id,
)
from scripts.notifier import Notifier
from scripts.logger import get_logger
from scripts.agents.orchestrator import TradingOrchestrator
from scripts.agents.base_agent import RiskDecision, SignalProposal
from scripts.quantmind_client import QuantMindClient
from scripts.trading_state import TradingState, TradingStatePersistError
from scripts.signals.fear_greed import fetch_fear_greed_signal
from scripts.signals.funding_rate import fetch_funding_rate_signal
from scripts.signals.order_book import fetch_order_book_imbalance
from scripts.signals.google_trends import fetch_trends_signal
from scripts.signals.on_chain import fetch_onchain_signal
from scripts.signals.liquidation_map import fetch_liquidation_signal
from scripts.signals.news_events import is_high_impact_window, get_next_event
from scripts.risk.circuit_breaker import CircuitBreaker
from scripts.risk.portfolio import PortfolioManager
from scripts.execution.twap import TWAPExecutor, TWAPOutcomeUnknownError
from scripts.regime.detector import RegimeDetector
from scripts.training.auto_retrain import AutoRetrainer
from scripts.arbitrage.multi_exchange import ArbitrageScanner


logger = get_logger(__name__)

# ---- Prometheus Metrics ----
BALANCE = Gauge("bot_balance", "Current balance in USDT")
TOTAL_PROFIT_LOSS = Gauge("bot_total_profit_loss", "Total profit or loss in USDT")
OPEN_POSITIONS = Gauge("bot_open_positions", "Number of open positions")
TRADES = Gauge("bot_trades", "Trades", ["symbol", "type", "price", "quantity"])
REGIME_GAUGE = Gauge("bot_market_regime", "Current market regime code",
                     ["symbol", "regime"])
PIPELINE_CYCLES = Counter("bot_pipeline_cycles_total", "Total pipeline cycles run")
PIPELINE_APPROVALS = Counter("bot_pipeline_approvals_total", "Approved signals")
PIPELINE_REJECTIONS = Counter("bot_pipeline_rejections_total", "Rejected signals")
CIRCUIT_BREAKER_EVENTS = Counter("bot_circuit_breaker_total", "Circuit breaker triggers",
                                  ["reason"])

# Regime type → numeric code for Prometheus
REGIME_CODES = {
    "bull-trending": 2,
    "bear-trending": -2,
    "ranging": 0,
    "high-volatility": 1,
    "low-volatility": -1,
    "transitioning": 0,
}

# ---- Autonomous operation control ----
BOT_STOP_FILE = "data/state/bot.stop"
BOT_LOCK_FILE = "data/state/bot.lock"
TRADING_STATE_PATH = "data/state/trading-state.json"
QUOTE_CURRENCY = "USDT"
DEFAULT_PAPER_BALANCE = 10_000.0
# Ichimoku's 52-bar span plus its 26-bar shift drop ~78 rows, and the ATR
# ratio needs 90 more; 200 candles leave enough rows after dropna.
MIN_CANDLES = 200
CORRELATION_WINDOW = 100
_stop_requested: bool = False   # set True by SIGTERM / SIGINT


def _signal_handler(signum: int, frame: Any) -> None:
    """Handle SIGTERM and SIGINT for graceful shutdown."""
    global _stop_requested
    logger.info("Shutdown signal %s received — stopping after current cycle", signum)
    _stop_requested = True


def _is_running() -> bool:
    """Return True while the bot should keep looping.

    Stops when either:
    - SIGTERM / SIGINT was received (_stop_requested flag)
    - The sentinel file data/state/bot.stop exists (written by dashboard Stop button)
    """
    if _stop_requested:
        return False
    return not os.path.exists(BOT_STOP_FILE)


def _atomic_write_json(path: str, data: Any, **kwargs: Any) -> None:
    """Write JSON so a concurrent reader (the dashboard) never sees a partial file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, **kwargs)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _ichimoku_midprice(high: pd.Series, low: pd.Series, period: int) -> pd.Series:
    """(highest high + lowest low) / 2 over `period` bars — the core Ichimoku line."""
    return (high.rolling(period).max() + low.rolling(period).min()) / 2


def _add_indicators(df: pd.DataFrame) -> None:
    """Add technical indicators to OHLCV DataFrame using pure pandas/numpy.

    Primary: Ichimoku Kinko Hyo (replaces RSI/MACD as the main signal source)
        ICH_tenkan  — Conversion Line  (9-period midprice)
        ICH_kijun   — Base Line        (26-period midprice)
        ICH_span_a  — Senkou Span A    (tenkan+kijun)/2, leading 26 bars
        ICH_span_b  — Senkou Span B    (52-period midprice), leading 26 bars
        ICH_cloud_top / ICH_cloud_bot  — current cloud boundaries (shifted)
        ICH_tk_cross — +1 bullish TK cross, -1 bearish TK cross, 0 none

    Supporting (kept for volatility sizing and mean-reversion):
        BBL_20_2.0, BBM_20_2.0, BBU_20_2.0
        ATRr_14
        OBV

    Args:
        df: DataFrame with columns open, high, low, close, volume.
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # --- Ichimoku Kinko Hyo ---
    tenkan = _ichimoku_midprice(high, low, 9)
    kijun  = _ichimoku_midprice(high, low, 26)
    span_a = (tenkan + kijun) / 2
    span_b = _ichimoku_midprice(high, low, 52)

    df["ICH_tenkan"] = tenkan
    df["ICH_kijun"]  = kijun
    # Leading spans shifted 26 bars forward (standard Ichimoku projection)
    df["ICH_span_a"] = span_a.shift(26)
    df["ICH_span_b"] = span_b.shift(26)
    # Current cloud = the spans that were projected 26 bars ago → shift(-26) of the shifted series
    # Equivalently: unshifted span_a/span_b are the "current applicable cloud"
    df["ICH_cloud_top"] = span_a.combine(span_b, max)
    df["ICH_cloud_bot"] = span_a.combine(span_b, min)
    # TK cross: +1 when tenkan crosses above kijun, -1 when crosses below
    tk_above = (tenkan > kijun).astype(int)
    df["ICH_tk_cross"] = tk_above.diff().fillna(0)

    # --- Bollinger Bands (20, 2) — kept for mean-reversion ranging strategy ---
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=1)
    df["BBL_20_2.0"] = bb_mid - 2 * bb_std
    df["BBM_20_2.0"] = bb_mid
    df["BBU_20_2.0"] = bb_mid + 2 * bb_std

    # --- ATR (14) — kept for volatility-based position sizing ---
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_20 = tr.rolling(20).mean()
    df["ATRr_14"] = atr / atr_20.replace(0, float("nan"))

    # --- OBV — kept for volume-trend confirmation ---
    direction = np.sign(close.diff()).fillna(0)
    df["OBV"] = (direction * volume).cumsum()


BOT_STATE_PATH  = "data/state/bot-state.json"
CHART_DATA_PATH = "data/state/chart-data.json"
_pnl_history: list = []          # module-level rolling P&L log


def _write_chart_data(symbol: str, df: pd.DataFrame, n_candles: int = 200) -> None:
    """Write the last N candles + Ichimoku values to a JSON file for the dashboard."""
    try:
        cols = ["open", "high", "low", "close", "volume",
                "ICH_tenkan", "ICH_kijun", "ICH_cloud_top", "ICH_cloud_bot",
                "ICH_span_a", "ICH_span_b", "ICH_tk_cross"]
        available = [c for c in cols if c in df.columns]
        chunk = df[available].tail(n_candles).copy()
        chunk.index = range(len(chunk))   # reset index for clean JSON

        # Add a simple timestamp sequence if no timestamp column
        if "timestamp" not in df.columns:
            chunk["timestamp"] = [int(datetime.now(timezone.utc).timestamp()) - (len(chunk) - i) * 300
                                   for i in range(len(chunk))]

        existing: dict = {}
        if os.path.exists(CHART_DATA_PATH):
            try:
                with open(CHART_DATA_PATH) as f:
                    existing = json.load(f)
            except Exception:
                existing = {}

        existing[symbol] = chunk.to_dict(orient="list")
        existing["_updated_at"] = datetime.now(timezone.utc).isoformat()

        _atomic_write_json(CHART_DATA_PATH, existing)
    except Exception as exc:
        logger.debug("Chart data write failed: %s", exc)


def _write_bot_state(
    running: bool,
    balance: float,
    initial_balance: float,
    daily_pnl_pct: float,
    weekly_pnl_pct: float,
    positions: Dict[str, Any],
    entry_prices: Dict[str, float],
    current_prices: Dict[str, float],
    regimes: Dict[str, Any],
    pipeline_stats: Dict[str, int],
    risk_state: Dict[str, Any],
    last_risk_metrics: Dict[str, float],
    recent_signals: list,
    recent_verdicts: list,
) -> None:
    """Write live bot state to disk so the Streamlit dashboard can read it.

    Called at the end of every trading cycle. Non-blocking: errors are silently
    logged so a disk issue never interrupts the trading loop.
    """
    global _pnl_history

    # Build positions dict with P&L
    pos_out: Dict[str, Any] = {}
    for sym, side in positions.items():
        if side is None:
            continue
        entry = entry_prices.get(sym, 0.0)
        current = current_prices.get(sym, entry)
        pnl_pct = ((current - entry) / entry) if entry > 0 else 0.0
        if side == "sell":
            pnl_pct = -pnl_pct
        pos_out[sym] = {
            "side": side,
            "entry_price": entry,
            "current_price": current,
            "pnl_pct": pnl_pct,
        }

    # Rolling P&L history (max 500 points)
    _pnl_history.append({"timestamp": time.time(), "balance": balance})
    if len(_pnl_history) > 500:
        _pnl_history = _pnl_history[-500:]

    # Circuit breaker flags come from the CircuitBreaker's persisted latches
    # (never re-derived from thresholds here).
    cb = risk_state.get("circuit_breaker") or {}
    max_corr = float(risk_state.get("max_pairwise_correlation", 0.0) or 0.0)

    state = {
        "running": running,
        "last_update": time.time(),
        "balance": balance,
        "initial_balance": initial_balance,
        "daily_pnl_pct": daily_pnl_pct,
        "weekly_pnl_pct": weekly_pnl_pct,
        "positions": pos_out,
        "regimes": regimes,
        "pipeline": pipeline_stats,
        "circuit_breakers": {
            "daily_loss_halt": bool(cb.get("daily_loss_halt")),
            "weekly_reduction": bool(cb.get("weekly_reduction")),
            "max_drawdown_halt": bool(cb.get("max_drawdown_halt")),
            "state_unreadable": bool(cb.get("state_unreadable") or risk_state.get("state_unreadable")),
            "halt_reason": cb.get("reason", ""),
            "resume_at": cb.get("resume_at"),
            "current_drawdown_pct": cb.get("drawdown_pct", 0.0),
            "correlation_spike": max_corr > 0.85,
            "vix_spike": False,          # Evaluated per signal in the risk analyst
            "concentration_limit": False,
        },
        "last_risk_metrics": last_risk_metrics,
        "recent_signals": recent_signals[-20:],
        "recent_verdicts": recent_verdicts[-20:],
        "pnl_history": _pnl_history[-200:],
    }

    try:
        _atomic_write_json(BOT_STATE_PATH, state, indent=2, default=str)
    except Exception as exc:
        logger.debug("Could not write bot state: %s", exc)


def get_news(symbol: str) -> list:
    """Fetch recent news articles for a cryptocurrency symbol.

    Args:
        symbol: Cryptocurrency symbol (e.g., "BTC").

    Returns:
        List of news article dicts from CryptoCompare, or empty list on error.
    """
    try:
        url = f"https://min-api.cryptocompare.com/data/v2/news/?lang=EN&categories={symbol}"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json().get("Data", [])
    except Exception as exc:
        logger.warning("News fetch failed for %s: %s", symbol, exc)
        return []


# Module-level Flair classifier singleton — loaded once, reused across all calls
_flair_classifier: Any = None


def _get_flair_classifier() -> Any:
    """Lazily load the Flair sentiment classifier exactly once (singleton).

    Loading TextClassifier from disk takes 5-10s. Calling it inside a loop
    every 60 seconds would cause unacceptable latency.
    """
    global _flair_classifier
    if _flair_classifier is None:
        try:
            from flair.models import TextClassifier
            _flair_classifier = TextClassifier.load("en-sentiment")
            logger.info("Flair sentiment classifier loaded")
        except Exception as exc:
            logger.warning("Flair classifier unavailable: %s — sentiment disabled", exc)
    return _flair_classifier


def get_sentiment(text: str) -> float:
    """Analyze sentiment of text using the flair library (singleton classifier).

    Args:
        text: News article body or title.

    Returns:
        Sentiment score in [-1.0, +1.0]. Positive = bullish, negative = bearish.
    """
    classifier = _get_flair_classifier()
    if classifier is None:
        return 0.0
    try:
        from flair.data import Sentence
        sentence = Sentence(text[:512])  # Limit length
        classifier.predict(sentence)
        score = sentence.labels[0].score
        direction = 1 if sentence.labels[0].value == "POSITIVE" else -1
        return float(score * direction)
    except Exception as exc:
        logger.debug("Sentiment analysis failed: %s", exc)
        return 0.0


def compute_sentiment_score(symbol: str, config: Dict[str, Any]) -> float:
    """Compute weighted sentiment score from recent news.

    Args:
        symbol: Trading symbol (e.g., "BTC/USDT").
        config: Bot configuration dict.

    Returns:
        Weighted sentiment score in [-1.0, +1.0].
    """
    if not config.get("sentiment_analysis", {}).get("enabled", False):
        return 0.0

    base_symbol = symbol.split("/")[0]
    news = get_news(base_symbol)
    if not news:
        return 0.0

    weighted_sentiments = []
    decay = config["sentiment_analysis"].get("time_decay_factor", 0.95)
    source_weights = config["sentiment_analysis"].get("source_weights", {})

    for article in news:
        try:
            published = article.get("published_on", 0)
            age_hours = (
                datetime.now(timezone.utc)
                - datetime.fromtimestamp(published, tz=timezone.utc)
            ).total_seconds() / 3600
            time_decay = decay ** age_hours
            source_weight = source_weights.get(article.get("source", ""), 0.5)
            sentiment_score = get_sentiment(article.get("body", ""))
            weighted_sentiments.append(sentiment_score * time_decay * source_weight)
        except Exception:
            continue

    return float(sum(weighted_sentiments) / len(weighted_sentiments)) if weighted_sentiments else 0.0



# ---------------------------------------------------------------------------
# Broker gate — the ONLY path to an entry order
# ---------------------------------------------------------------------------

class TradeBlockedError(RuntimeError):
    """execute_trade refused to send an order because an invariant failed."""


def verify_trade_authorization(
    risk_decision: Optional[RiskDecision],
    signal: Optional[SignalProposal],
    symbol: str,
) -> str:
    """Enforce the CLAUDE.md broker invariant. Returns the side to trade.

    Requires an approved RiskDecision with no circuit breaker, whose signal_id
    matches the SignalProposal being executed, for the same symbol.

    Raises:
        TradeBlockedError: if any condition fails.
    """
    if risk_decision is None or not risk_decision.is_approved():
        raise TradeBlockedError("no approved RiskDecision")
    if risk_decision.circuit_breaker_triggered:
        raise TradeBlockedError("circuit breaker triggered")
    if signal is None:
        raise TradeBlockedError("no SignalProposal for the approved decision")
    if signal.signal_id != risk_decision.signal_id:
        raise TradeBlockedError(
            f"signal_id mismatch: decision={risk_decision.signal_id} signal={signal.signal_id}"
        )
    if signal.symbol != symbol:
        raise TradeBlockedError(f"symbol mismatch: signal={signal.symbol} loop={symbol}")
    if signal.side not in ("buy", "sell"):
        raise TradeBlockedError(f"invalid side {signal.side!r}")
    size = risk_decision.adjusted_size_pct
    if not isinstance(size, (int, float)) or not math.isfinite(size) or not 0 < size <= 1:
        raise TradeBlockedError(f"approved size {size!r} is not in (0, 1]")
    return signal.side


def combine_size_multipliers(*factors: float) -> float:
    """Product of post-approval size factors, each clamped to [0, 1].

    Research sizing, the regime multiplier and the blended external signal
    may only SHRINK a size the risk analyst approved — never grow it. A
    non-finite factor counts as 0 (no trade).
    """
    result = 1.0
    for factor in factors:
        try:
            value = float(factor)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(value):
            return 0.0
        result *= min(max(value, 0.0), 1.0)
    return result


def _confirmed_fill(order: Dict[str, Any], requested: float, fallback_price: float,
                    client_order_id: str, what: str) -> Tuple[float, float]:
    """(filled, price) of an accepted order; an unconfirmed fill is an unknown outcome."""
    filled = order.get("filled")
    if filled is None:
        if order.get("status") != "closed":
            raise OrderStatusUnknownError(
                f"{what}: status {order.get('status')!r} with no filled amount", client_order_id)
        filled = requested
    filled = float(filled)
    if not math.isfinite(filled) or filled <= 0:
        raise OrderStatusUnknownError(f"{what}: exchange reported filled={filled}", client_order_id)
    price = float(order.get("average") or order.get("price") or fallback_price)
    return min(filled, requested), price


def execute_trade(
    exchange: Exchange,
    notifier: Notifier,
    risk_decision: RiskDecision,
    signal: Optional[SignalProposal],
    symbol: str,
    current_price: float,
    equity: float,
    size_multiplier: float = 1.0,
    dry_run: bool = True,
    twap_executor: Optional[TWAPExecutor] = None,
    should_abort: Optional[Callable[[], bool]] = None,
) -> Optional[Dict[str, Any]]:
    """Execute an entry ONLY after a valid RiskDecision approval.

    Args:
        risk_decision: Approved RiskDecision from risk-analyst.
        signal: The SignalProposal the decision refers to.
        symbol: Trading pair.
        current_price: Current market price.
        equity: Total portfolio equity in quote currency.
        size_multiplier: Post-approval scaling (research, regime, external
            signals). Clamped to [0, 1] — it can only shrink an approved size.
        dry_run: If True, simulate the fill without sending an order.
        twap_executor: When given and the order is large enough, the approved
            amount is split into slices (never more than the approved amount).
        should_abort: Passed to TWAP; checked between slices.

    Returns:
        Fill dict {side, amount, price, client_order_id}, or None if the trade
        was blocked or rejected.

    Raises:
        OrderStatusUnknownError (incl. TWAPOutcomeUnknownError): the order may
        have filled; the caller must block the symbol until it is reconciled.
        The exception carries ``side`` and ``amount`` attributes.
    """
    try:
        side = verify_trade_authorization(risk_decision, signal, symbol)
    except TradeBlockedError as exc:
        logger.critical("POLICY VIOLATION blocked for %s: %s", symbol, exc)
        notifier.send_message(f"[BLOCKED] {symbol}: {exc}")
        return None

    multiplier = combine_size_multipliers(size_multiplier)
    size_pct = risk_decision.adjusted_size_pct * multiplier
    if not (math.isfinite(current_price) and current_price > 0 and math.isfinite(equity) and equity > 0):
        logger.warning("[%s] Invalid price/equity (%s/%s) — skipping", symbol, current_price, equity)
        return None
    amount = (equity * size_pct) / current_price
    if not math.isfinite(amount) or amount <= 0:
        logger.warning("[%s] Computed trade amount is zero — skipping", symbol)
        return None
    use_twap = twap_executor is not None and twap_executor.should_use_twap(amount * current_price)

    msg = (
        f"[{symbol}] {side.upper()} {amount:.6f} @ {current_price:.2f} | "
        f"size={size_pct:.4f} | VaR={risk_decision.var_95:.4f} | "
        f"signal_id={risk_decision.signal_id}"
        + (f" | TWAP x{twap_executor.slices}" if use_twap else "")
    )

    if dry_run:
        logger.info("[DRY RUN] %s", msg)
        notifier.send_message(f"[DRY RUN] {msg}")
        TRADES.labels(symbol, side, str(round(current_price, 2)), str(round(amount, 6))).set(1)
        return {"side": side, "amount": amount, "price": current_price, "client_order_id": None}

    if use_twap:
        logger.info("Placing TWAP order: %s", msg)
        try:
            result = twap_executor.execute(exchange, symbol, side, amount, current_price,
                                           should_abort=should_abort)
        except TWAPOutcomeUnknownError as exc:
            exc.side, exc.amount = side, amount
            raise
        if result["filled"] <= 0:
            logger.error("[%s] TWAP filled nothing: %s", symbol, result["stopped_reason"])
            notifier.send_message(f"[REJECTED] {symbol} TWAP: {result['stopped_reason']}")
            return None
        if result["stopped_reason"]:
            notifier.send_message(f"[TWAP PARTIAL] {symbol}: {result['stopped_reason']}")
        fill_price = result["average_price"] or current_price
        TRADES.labels(symbol, side, str(round(fill_price, 2)), str(round(result["filled"], 6))).set(1)
        notifier.send_message(f"{msg} | filled={result['filled']:.6f} in {result['slices_done']} slices")
        return {"side": side, "amount": result["filled"], "price": fill_price,
                "client_order_id": result["slice_client_ids"][0]}

    client_order_id = new_client_order_id()
    logger.info("Placing order: %s client_id=%s", msg, client_order_id)
    try:
        order = exchange.create_order(symbol, "market", side, amount, client_order_id=client_order_id)
        filled, fill_price = _confirmed_fill(order, amount, current_price, client_order_id,
                                             f"{side} {amount:.6f} {symbol}")
    except OrderRejectedError as exc:
        logger.error("[%s] Order rejected: %s", symbol, exc)
        notifier.send_message(f"[REJECTED] {symbol}: {exc}")
        return None
    except OrderStatusUnknownError as exc:
        exc.side, exc.amount = side, amount
        raise

    logger.info("[%s] Order filled: id=%s status=%s filled=%.6f @ %.2f",
                symbol, order.get("id"), order.get("status"), filled, fill_price)
    TRADES.labels(symbol, side, str(round(fill_price, 2)), str(round(filled, 6))).set(1)
    notifier.send_message(f"{msg} | order_id={order.get('id')} status={order.get('status')}")
    return {"side": side, "amount": filled, "price": fill_price, "client_order_id": client_order_id}


def close_position_order(
    exchange: Exchange,
    notifier: Notifier,
    symbol: str,
    side: str,
    amount: float,
    current_price: float,
    pnl: float,
    dry_run: bool = True,
) -> bool:
    """Place the opposing order to close a position (trailing stop / take-profit).

    Exits deliberately do not require a RiskDecision and are never blocked by
    the circuit breaker: reducing exposure must always be possible.

    Returns:
        True if the whole position closed (or was simulated), False if the
        exchange rejected the order (position still open).

    Raises:
        OrderStatusUnknownError: the close may have (partly) filled; the caller
        must block the symbol until it is reconciled.
    """
    msg = f"[{symbol}] CLOSE {side.upper()} {amount:.6f} @ {current_price:.2f} | PnL={pnl*100:.2f}%"
    if amount <= 0:
        logger.warning("[%s] Close order amount is zero — skipping", symbol)
        return False
    if dry_run:
        logger.info("[DRY RUN] %s", msg)
        notifier.send_message(f"[DRY RUN] {msg}")
        return True
    client_order_id = new_client_order_id()
    try:
        order = exchange.create_order(symbol, "market", side, amount, client_order_id=client_order_id)
    except OrderRejectedError as exc:
        logger.error("[%s] Close order rejected: %s", symbol, exc)
        notifier.send_message(f"[ERROR] Close order rejected for {symbol}: {exc}")
        return False
    filled, _ = _confirmed_fill(order, amount, current_price, client_order_id, f"close {symbol}")
    if filled < amount * 0.999:
        raise OrderStatusUnknownError(
            f"close {symbol}: only {filled:.6f} of {amount:.6f} filled", client_order_id)
    logger.info("[%s] Close order filled: id=%s status=%s", symbol, order.get("id"), order.get("status"))
    notifier.send_message(msg)
    return True


# ---------------------------------------------------------------------------
# Start-up guards and data helpers
# ---------------------------------------------------------------------------

def resolve_dry_run(config: Dict[str, Any], cli_dry_run: bool) -> bool:
    """Decide whether to run in dry-run mode. Defaults to dry-run.

    Live trading requires config `dry_run: false`. The --dry-run flag or a
    truthy DRY_RUN env var always forces dry-run; the env var can never turn
    live trading on.
    """
    env = os.environ.get("DRY_RUN", "").strip().lower()
    if cli_dry_run or env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off") and config.get("dry_run", True):
        logger.warning("DRY_RUN=%s ignored — live trading must be enabled in the config file", env)
    return config.get("dry_run", True) is not False


def _acquire_single_instance_lock() -> Any:
    """Hold an exclusive lock so two bots can never trade the same account."""
    os.makedirs(os.path.dirname(BOT_LOCK_FILE), exist_ok=True)
    handle = open(BOT_LOCK_FILE, "a+")
    try:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        logger.warning("fcntl unavailable — single-instance lock not enforced on this OS")
    except OSError:
        handle.close()
        raise RuntimeError(f"Another bot instance holds {BOT_LOCK_FILE} — refusing to start")
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def _prepare_dataframe(ohlcv: list) -> pd.DataFrame:
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["returns"] = df["close"].pct_change()
    df["volatility"] = df["returns"].rolling(20).std()
    _add_indicators(df)
    df.dropna(inplace=True)
    return df


def _atr_ratio(df: pd.DataFrame) -> float:
    """Current ATR ratio relative to its 90-row average (1.0 if not computable)."""
    if df is None or "ATRr_14" not in df.columns or len(df) < 90:
        return 1.0
    recent = float(df["ATRr_14"].iloc[-1])
    avg = float(df["ATRr_14"].rolling(90).mean().iloc[-1])
    return recent / avg if avg > 0 else 1.0


def _pairwise_correlations(closes: Dict[str, list]) -> Dict[str, Dict[str, float]]:
    """Absolute return correlation for every symbol pair, as a nested dict."""
    matrix: Dict[str, Dict[str, float]] = {s: {} for s in closes}
    for s1, s2 in itertools.combinations(closes, 2):
        c1, c2 = closes[s1], closes[s2]
        n = min(len(c1), len(c2))
        if n <= 5:
            continue
        a, b = np.array(c1[-n:], dtype=float), np.array(c2[-n:], dtype=float)
        r1, r2 = np.diff(a) / a[:-1], np.diff(b) / b[:-1]
        if np.std(r1) > 0 and np.std(r2) > 0:
            corr = abs(float(np.corrcoef(r1, r2)[0, 1]))
            if not np.isnan(corr):
                matrix[s1][s2] = matrix[s2][s1] = corr
    return matrix


def _max_pairwise_correlation(closes: Dict[str, list]) -> float:
    matrix = _pairwise_correlations(closes)
    return max((c for row in matrix.values() for c in row.values()), default=0.0)


def _blended_external_signal(config: Dict[str, Any], symbol: str, exchange: Exchange) -> float:
    """Weighted sum of the optional external signals (all weights default to 0)."""
    sig_cfg = config.get("signals") or {}
    tasks = {
        "fear_greed": (fetch_fear_greed_signal, [], sig_cfg.get("fear_greed_weight", 0.0)),
        "funding_rate": (fetch_funding_rate_signal, [symbol], sig_cfg.get("funding_rate_weight", 0.0)),
        "order_book": (fetch_order_book_imbalance, [symbol, exchange.exchange],
                       sig_cfg.get("order_book_weight", 0.0)),
        "google_trends": (fetch_trends_signal, [symbol], sig_cfg.get("google_trends_weight", 0.0)),
        "on_chain": (fetch_onchain_signal, [symbol, sig_cfg.get("glassnode_api_key", "")],
                     sig_cfg.get("on_chain_weight", 0.0)),
        "liquidation_map": (fetch_liquidation_signal, [symbol], sig_cfg.get("liquidation_map_weight", 0.0)),
    }
    active = {name: t for name, t in tasks.items() if t[2]}
    if not active:
        return 0.0
    blended = 0.0
    pool = ThreadPoolExecutor(max_workers=len(active))
    try:
        futures = {pool.submit(fn, *args): (name, weight) for name, (fn, args, weight) in active.items()}
        for fut in as_completed(futures, timeout=10):
            name, weight = futures[fut]
            try:
                value = float(fut.result(timeout=0))
                if math.isfinite(value):
                    blended += value * float(weight)
            except Exception as exc:
                logger.debug("[%s] Signal %s failed: %s", symbol, name, exc)
    except Exception as exc:  # as_completed timeout: use what arrived
        logger.debug("[%s] Signal blending incomplete: %s", symbol, exc)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return blended


def _external_signal_factor(blended: float) -> float:
    """Master's ±10% adjustment, capped at 1.0 by combine_size_multipliers."""
    return 1.0 + max(-0.1, min(0.1, blended * 0.1))


def _handle_unknown_order(
    state: TradingState, notifier: Notifier, symbol: str, side: str, amount: float,
    exc: OrderStatusUnknownError,
) -> None:
    logger.critical("[%s] ORDER STATUS UNKNOWN (client_id=%s): %s — symbol blocked until reconciled",
                    symbol, exc.client_order_id, exc)
    notifier.send_message(
        f"[ACTION REQUIRED] {symbol} order status unknown (client_id={exc.client_order_id}). "
        f"Check the exchange, then remove '{symbol}' from 'unreconciled' in {TRADING_STATE_PATH}."
    )
    # Updates the in-memory block before writing, so the symbol stays blocked
    # for this process even if the write fails (TradingStatePersistError).
    state.mark_unreconciled(symbol, side, amount, exc.client_order_id, str(exc))


class _Retrainer:
    """Runs AutoRetrainer off the trading loop: at most one run at a time and
    at most one per cooldown, so a training job never stalls exit management."""

    COOLDOWN_S = 24 * 3600

    def __init__(self, auto_retrainer: AutoRetrainer) -> None:
        self._auto = auto_retrainer
        self._thread: Optional[threading.Thread] = None
        self._last_start = 0.0

    def record_close(self, won: bool, config: Dict[str, Any], notifier: Notifier) -> None:
        try:
            self._auto.record_trade(won)
            if not self._auto.should_retrain():
                return
        except Exception as exc:
            logger.debug("AutoRetrainer record failed: %s", exc)
            return
        if self._thread is not None and self._thread.is_alive():
            return
        if time.time() - self._last_start < self.COOLDOWN_S:
            return
        self._last_start = time.time()
        self._thread = threading.Thread(target=self._auto.trigger_retraining,
                                        args=(config, notifier), daemon=True, name="auto-retrain")
        self._thread.start()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_bot(config: Dict[str, Any], dry_run: bool = True) -> None:
    """Main trading loop with ruflo multi-agent orchestration.

    Each cycle:
        1. Fetch prices and TOTAL equity; skip the whole cycle if either fails.
        2. Feed equity to the CircuitBreaker (persisted peak, day/week
           baselines and latches).
        3. Manage exits for open positions (persisted across restarts) — exits
           are never blocked by the circuit breaker or the news filter.
        4. If no breaker is open and no news window is active, run
           market-analyst → strategist → risk-analyst for symbols without a
           position, and execute ONLY an approved, signal-matched decision.
    """
    global _stop_requested
    _stop_requested = False

    lock_handle = _acquire_single_instance_lock()

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    if os.path.exists(BOT_STOP_FILE):
        os.remove(BOT_STOP_FILE)
        logger.info("Cleared previous stop sentinel")

    # ---- Initialize components ----
    exchange = Exchange(config)
    if not dry_run and not exchange.has_credentials:
        raise RuntimeError("Live trading requested but exchange API keys are not set")
    notifier = Notifier(config)
    state = TradingState(TRADING_STATE_PATH)          # raises if unreadable
    circuit_breaker = CircuitBreaker(config)           # the ONE breaker for this process
    orchestrator = TradingOrchestrator(config, circuit_breaker=circuit_breaker)
    ai_engine = AIEngine(config)
    qm_client = QuantMindClient(config)

    # ---- Enhancement modules ----
    portfolio_manager = PortfolioManager(config)
    twap_executor = TWAPExecutor(config)
    regime_detector = RegimeDetector()
    retrainer = _Retrainer(AutoRetrainer(config))
    arb_scanner = ArbitrageScanner(config)
    last_cb_alert = 0.0

    symbols = list(config["data"]["symbols"])
    timeframe = config["data"]["timeframe"]
    candles = max(int(config["data"].get("lookback", MIN_CANDLES)), MIN_CANDLES)
    # Spot accounts cannot short: sell signals with no position are skipped
    # unless the account supports it (margin/futures) and allow_short is set.
    allow_short = bool((config.get("trading") or {}).get("allow_short", False))

    if dry_run:
        state.init_paper_cash(config.get("paper_balance", DEFAULT_PAPER_BALANCE))

    symbol_close_cache: Dict[str, list] = {s: [] for s in symbols}
    current_prices: Dict[str, float] = {}
    regime_cache: Dict[str, Any] = {}
    recent_signals_cache: list = []
    recent_verdicts_cache: list = []
    last_risk_metrics: Dict[str, float] = {}
    pipeline_stats: Dict[str, int] = {"cycles": 0, "approvals": 0, "rejections": 0, "cb_events": 0}
    equity = 0.0
    initial_equity: Optional[float] = None
    pnl: Dict[str, float] = {"daily_pnl_pct": 0.0, "weekly_pnl_pct": 0.0}
    # Set when the trading state could not be written (e.g. disk full): the
    # in-memory positions keep being managed, but no new entries until restart.
    state_persist_error: Optional[str] = None

    if state.positions:
        logger.info("Restored open positions: %s", list(state.positions))
    if state.unreconciled:
        notifier.send_message(f"[ACTION REQUIRED] Unreconciled orders block: {list(state.unreconciled)}")
    logger.info("Bot started | symbols=%s | dry_run=%s | candles=%d", symbols, dry_run, candles)

    while _is_running():
        try:
            PIPELINE_CYCLES.inc()
            pipeline_stats["cycles"] += 1

            # ---- Prices and TOTAL equity: skip the whole cycle on any data failure ----
            priced = sorted(set(symbols) | set(state.positions))
            try:
                current_prices = {s: exchange.get_price(s) for s in priced}
                if dry_run:
                    equity = state.paper_equity(current_prices)
                else:
                    equity = exchange.get_equity(QUOTE_CURRENCY, priced, current_prices)
                pnl = circuit_breaker.update_equity(equity)
            except (ExchangeDataError, ValueError) as exc:
                logger.error("Skipping cycle — account data unavailable: %s", exc)
                time.sleep(60)
                continue
            if initial_equity is None:
                initial_equity = equity

            BALANCE.set(equity)
            TOTAL_PROFIT_LOSS.set(equity - initial_equity)
            OPEN_POSITIONS.set(len(state.positions))

            # ---- Entry gates (exits below are never gated) ----
            halt_reason = circuit_breaker.hard_halt_reason()
            if halt_reason:
                logger.warning("Circuit breaker open — new entries halted: %s", halt_reason)
                if time.time() - last_cb_alert > 3600:
                    status = circuit_breaker.status()
                    notifier.send_message(
                        f"[CIRCUIT BREAKER] New entries halted: {status['reason']} "
                        f"| Resume at: {status['resume_at']}"
                    )
                    last_cb_alert = time.time()
            news_block = False
            if not halt_reason and is_high_impact_window():
                next_ev = get_next_event()
                news_block = True
                logger.info("High-impact event window (%s) — new entries paused",
                            next_ev["name"] if next_ev else "unknown event")
            if state_persist_error:
                logger.error("Trading state not persisted (%s) — new entries halted until restart",
                             state_persist_error)
            entries_allowed = not halt_reason and not news_block and not state_persist_error

            # ---- Arbitrage scan (alert only, never trades) ----
            if config.get("arbitrage", {}).get("enabled", False):
                for sym in symbols:
                    try:
                        arb_opp = arb_scanner.scan(sym)
                        if arb_opp:
                            notifier.send_message(
                                f"[ARBITRAGE] {sym}: buy {arb_opp['buy_exchange']} "
                                f"@ {arb_opp['buy_price']:.4f}, sell {arb_opp['sell_exchange']} "
                                f"@ {arb_opp['sell_price']:.4f}, spread={arb_opp['spread_pct']:.3f}%"
                            )
                    except Exception as arb_exc:
                        logger.debug("Arbitrage scan error for %s: %s", sym, arb_exc)

            blocked = state.blocked_symbols(priced)
            for symbol in priced:
                if symbol in blocked:
                    logger.warning("[%s] Blocked: unreconciled order — skipping until reconciled", symbol)
                    continue
                try:
                    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=candles)
                    if not ohlcv:
                        logger.warning("[%s] Empty OHLCV response — skipping", symbol)
                        continue
                    df = _prepare_dataframe(ohlcv)
                    if symbol in symbol_close_cache:
                        symbol_close_cache[symbol] = df["close"].values[-CORRELATION_WINDOW:].tolist()
                    _write_chart_data(symbol, df)

                    if len(df) < 30:
                        logger.warning("[%s] Insufficient data after indicators (%d rows)", symbol, len(df))
                        continue

                    current_price = current_prices[symbol]

                    # ---- Manage existing position exits ----
                    pos = state.positions.get(symbol)
                    if pos is not None:
                        _manage_exit(config, df, state, exchange, notifier, symbol, pos,
                                     current_price, dry_run, retrainer)
                        continue

                    if not entries_allowed or symbol not in symbols:
                        continue

                    # ---- Market regime (GaussianMixture) — may only shrink size ----
                    try:
                        regime = regime_detector.predict(df)
                        regime_factor = regime_detector.get_position_multiplier(regime)
                    except Exception as rd_exc:
                        logger.debug("[%s] Regime detect failed: %s", symbol, rd_exc)
                        regime_factor = 0.8

                    blended = _blended_external_signal(config, symbol, exchange)

                    # ---- Run multi-agent pipeline for new entries ----
                    risk_positions = state.risk_positions(current_prices)
                    portfolio_state = {
                        "balance": equity,
                        "daily_pnl_pct": pnl["daily_pnl_pct"],
                        "weekly_pnl_pct": pnl["weekly_pnl_pct"],
                        "portfolio_peak": pnl["portfolio_peak"],
                        "open_positions": risk_positions,
                        "atr_ratio": _atr_ratio(df),
                        "correlations": _pairwise_correlations(symbol_close_cache),
                    }
                    risk_decision = orchestrator.run_pipeline(
                        df=df, symbols=[symbol], ai_engine=ai_engine,
                        portfolio_state=portfolio_state,
                    )
                    signal_proposal = orchestrator._last_signal
                    _cache_dashboard_items(orchestrator, symbol, regime_cache,
                                           recent_verdicts_cache, recent_signals_cache)

                    if risk_decision is None:
                        continue

                    if risk_decision.circuit_breaker_triggered:
                        CIRCUIT_BREAKER_EVENTS.labels(
                            reason=(risk_decision.circuit_breaker_reason or "UNKNOWN").split(":")[0]
                        ).inc()
                        pipeline_stats["cb_events"] += 1
                        logger.warning("[%s] Circuit breaker: %s", symbol, risk_decision.circuit_breaker_reason)

                    last_risk_metrics.update({
                        "var_95": risk_decision.var_95,
                        "cvar_95": risk_decision.cvar_95,
                        "sharpe_ratio": risk_decision.sharpe_ratio,
                        "drawdown_pct": pnl.get("drawdown_pct", 0.0),
                    })

                    if not risk_decision.is_approved():
                        PIPELINE_REJECTIONS.inc()
                        pipeline_stats["rejections"] += 1
                        continue

                    if signal_proposal is not None and signal_proposal.side == "sell" and not allow_short:
                        logger.info("[%s] Sell signal skipped — no position and shorting disabled", symbol)
                        continue

                    # Portfolio correlation guard (master's BTC/ETH rule)
                    meta = {s: {"side": p["side"], "concentration_pct": p["value"] / equity}
                            for s, p in risk_positions.items()}
                    if not portfolio_manager.correlation_check(symbol, meta):
                        logger.info("[%s] Correlation block — skipping trade", symbol)
                        PIPELINE_REJECTIONS.inc()
                        pipeline_stats["rejections"] += 1
                        continue

                    PIPELINE_APPROVALS.inc()
                    pipeline_stats["approvals"] += 1

                    # Post-approval sizing: every factor may only shrink the size.
                    research_factor = 1.0
                    if config.get("quantmind", {}).get("research_position_sizing", True):
                        research_factor = qm_client.get_research_signal_multiplier(symbol)
                    size_multiplier = combine_size_multipliers(
                        research_factor, regime_factor, _external_signal_factor(blended)
                    )
                    logger.info("[%s] Size factors: research=%.3f regime=%.3f signal=%.3f -> x%.3f",
                                symbol, research_factor, regime_factor,
                                _external_signal_factor(blended), size_multiplier)

                    try:
                        fill = execute_trade(
                            exchange=exchange, notifier=notifier,
                            risk_decision=risk_decision, signal=signal_proposal,
                            symbol=symbol, current_price=current_price, equity=equity,
                            size_multiplier=size_multiplier, dry_run=dry_run,
                            twap_executor=twap_executor,
                            should_abort=lambda: (not _is_running()) or circuit_breaker.is_open(),
                        )
                    except TWAPOutcomeUnknownError as exc:
                        # Block the symbol first; then record the confirmed slices so the
                        # operator sees them when reconciling.
                        try:
                            _handle_unknown_order(state, notifier, symbol, exc.side, exc.amount, exc)
                        finally:
                            if exc.filled > 0:
                                if dry_run:
                                    state.paper_fill(exc.side, exc.filled, exc.average_price or current_price)
                                state.open_position(symbol, exc.side, exc.filled,
                                                    exc.average_price or current_price,
                                                    risk_decision.signal_id,
                                                    exc.slice_client_ids[0] if exc.slice_client_ids else None)
                        continue
                    except OrderStatusUnknownError as exc:
                        _handle_unknown_order(state, notifier, symbol, getattr(exc, "side", "?"),
                                              getattr(exc, "amount", 0.0), exc)
                        continue

                    if fill is not None:
                        if dry_run:
                            state.paper_fill(fill["side"], fill["amount"], fill["price"])
                        state.open_position(symbol, fill["side"], fill["amount"], fill["price"],
                                            risk_decision.signal_id, fill["client_order_id"])

                except TradingStatePersistError as exc:
                    state_persist_error = state_persist_error or str(exc)
                    logger.critical("[%s] State write failed: %s — new entries halted", symbol, exc)
                    notifier.send_message(
                        f"[ACTION REQUIRED] {symbol}: trading state could not be saved ({exc}). "
                        f"New entries halted; check disk and {TRADING_STATE_PATH}, then restart."
                    )
                except Exception as exc:
                    logger.exception("Error in trading loop for %s: %s", symbol, exc)
                    notifier.send_message(f"[ERROR] Trading loop error for {symbol}: {exc}")

            # ---- Pairwise correlation telemetry for the risk analyst ----
            if len(symbols) > 1:
                orchestrator.update_portfolio_correlation(_max_pairwise_correlation(symbol_close_cache))

            _write_dashboard_state(True, equity, initial_equity, pnl, state, current_prices,
                                   regime_cache, pipeline_stats, orchestrator, last_risk_metrics,
                                   recent_signals_cache, recent_verdicts_cache)
            time.sleep(60)

        except Exception as exc:
            logger.exception("Main bot loop error: %s", exc)
            notifier.send_message(f"[ERROR] Main bot loop: {exc}")
            time.sleep(60)

    logger.info("Bot loop exited cleanly | cycles=%d approvals=%d",
                pipeline_stats["cycles"], pipeline_stats["approvals"])
    _write_dashboard_state(False, equity, initial_equity or equity, pnl, state, current_prices,
                           regime_cache, pipeline_stats, orchestrator, last_risk_metrics,
                           recent_signals_cache, recent_verdicts_cache)
    if os.path.exists(BOT_STOP_FILE):
        os.remove(BOT_STOP_FILE)
    lock_handle.close()


def _manage_exit(
    config: Dict[str, Any], df: pd.DataFrame, state: TradingState, exchange: Exchange,
    notifier: Notifier, symbol: str, pos: Dict[str, Any], current_price: float, dry_run: bool,
    retrainer: Optional[_Retrainer] = None,
) -> None:
    """Trailing stop / take-profit for an open position (state persisted)."""
    entry = pos["entry_price"]
    pnl = (current_price - entry) / entry if entry > 0 else 0.0
    if pos["side"] == "sell":
        pnl = -pnl  # a short gains when the price falls
    trading_cfg = config.get("trading") or {}
    take_profit_pct = trading_cfg.get("take_profit_percentage", 0.04)
    if trading_cfg.get("dynamic_take_profit", {}).get("enabled"):
        vol = float(df["volatility"].iloc[-1])
        take_profit_pct = vol * trading_cfg["dynamic_take_profit"].get("volatility_multiplier", 2)
    trailing_pct = trading_cfg.get("trailing_stop", {}).get("percentage", 0.01)

    try:
        state.update_extreme(symbol, current_price)
    except TradingStatePersistError as exc:  # in-memory extreme is updated; never skip the exit check
        logger.error("[%s] Could not persist trailing extreme: %s", symbol, exc)
    extreme = pos["extreme_price"]
    if pos["side"] == "buy":
        should_close = current_price < extreme * (1 - trailing_pct) or pnl > take_profit_pct
        close_side = "sell"
    else:
        should_close = current_price > extreme * (1 + trailing_pct) or pnl > take_profit_pct
        close_side = "buy"

    if not should_close:
        return
    logger.info("[%s] Closing %s position | PnL=%.4f", symbol, pos["side"], pnl)
    try:
        closed = close_position_order(exchange, notifier, symbol, close_side, pos["amount"],
                                      current_price, pnl, dry_run=dry_run)
    except OrderStatusUnknownError as exc:
        _handle_unknown_order(state, notifier, symbol, close_side, pos["amount"], exc)
        return
    if closed:
        if dry_run:
            state.paper_fill(close_side, pos["amount"], current_price)
        TRADES.labels(symbol, close_side, str(round(current_price, 2)), str(round(pos["amount"], 6))).set(1)
        state.close_position(symbol)
        if retrainer is not None:
            retrainer.record_close(pnl > 0, config, notifier)


def _cache_dashboard_items(
    orchestrator: TradingOrchestrator, symbol: str, regime_cache: Dict[str, Any],
    recent_verdicts: list, recent_signals: list,
) -> None:
    last_regime = orchestrator._last_regime
    if last_regime is not None:
        REGIME_GAUGE.labels(symbol=symbol, regime=last_regime.regime_type).set(
            REGIME_CODES.get(last_regime.regime_type, 0)
        )
        regime_cache[symbol] = {
            "regime": last_regime.regime_type,
            "confidence": last_regime.confidence,
            "indicators": last_regime.indicator_values,
        }
        recent_verdicts.append({
            "regime_type": last_regime.regime_type,
            "confidence": last_regime.confidence,
            "symbols": last_regime.symbols,
            "timestamp": last_regime.timestamp,
            "verdict_id": last_regime.verdict_id,
            "indicator_values": last_regime.indicator_values,
        })
        del recent_verdicts[:-50]
    last_signal = orchestrator._last_signal
    if last_signal is not None:
        recent_signals.append({
            "symbol": last_signal.symbol,
            "side": last_signal.side,
            "size_pct": last_signal.size_pct,
            "confidence": last_signal.confidence,
            "strategy_name": last_signal.strategy_name,
            "anomaly_type": last_signal.anomaly_type,
            "anomaly_score": last_signal.anomaly_score,
            "regime_verdict_id": last_signal.regime_verdict_id,
            "signal_id": last_signal.signal_id,
            "timestamp": last_signal.timestamp,
        })
        del recent_signals[:-50]


def _write_dashboard_state(
    running: bool, equity: float, initial_equity: Optional[float], pnl: Dict[str, float],
    state: TradingState, current_prices: Dict[str, float], regime_cache: Dict[str, Any],
    pipeline_stats: Dict[str, int], orchestrator: TradingOrchestrator,
    last_risk_metrics: Dict[str, float], recent_signals: list, recent_verdicts: list,
) -> None:
    try:
        _write_bot_state(
            running=running,
            balance=equity,
            initial_balance=initial_equity or equity,
            daily_pnl_pct=pnl.get("daily_pnl_pct", 0.0),
            weekly_pnl_pct=pnl.get("weekly_pnl_pct", 0.0),
            positions={s: p["side"] for s, p in state.positions.items()},
            entry_prices={s: p["entry_price"] for s, p in state.positions.items()},
            current_prices=current_prices,
            regimes=regime_cache,
            pipeline_stats=dict(pipeline_stats),
            risk_state=orchestrator.get_risk_state(),
            last_risk_metrics=dict(last_risk_metrics),
            recent_signals=list(recent_signals),
            recent_verdicts=list(recent_verdicts),
        )
    except Exception as exc:
        logger.warning("State write failed: %s", exc)


if __name__ == "__main__":
    """Standalone entry point — runs the bot without Streamlit.

    Usage:
        python -m scripts.bot                        # uses config.yaml (dry-run unless dry_run: false)
        python -m scripts.bot --config custom.yaml
        python -m scripts.bot --dry-run              # force dry-run mode
        DRY_RUN=true python -m scripts.bot           # force dry-run mode (can never enable live)

    Stops cleanly on Ctrl+C, SIGTERM, or when data/state/bot.stop is created.
    """
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Crypto Trading Bot — standalone mode")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--dry-run", action="store_true",
                        help="Force dry-run mode (no real orders)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_bot(cfg, dry_run=resolve_dry_run(cfg, args.dry_run))

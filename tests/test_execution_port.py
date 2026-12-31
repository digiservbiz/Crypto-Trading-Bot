"""Tests for the fixes ported into master's bot.py: TWAP behind the broker
gate, shrink-only sizing, unknown-order blocking, exits that are never gated,
and one-cycle runs of run_bot with a fake exchange (no network)."""

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

_ai_stub = types.ModuleType("scripts.inference.ai_engine")
_ai_stub.AIEngine = object
sys.modules.setdefault("scripts.inference.ai_engine", _ai_stub)

from scripts import bot  # noqa: E402
from scripts.agents.base_agent import RiskDecision, SignalProposal  # noqa: E402
from scripts.agents.orchestrator import TradingOrchestrator  # noqa: E402
from scripts.exchange import ExchangeDataError, OrderRejectedError, OrderStatusUnknownError  # noqa: E402
from scripts.execution.twap import TWAPExecutor, TWAPOutcomeUnknownError  # noqa: E402
from scripts.risk.circuit_breaker import CircuitBreaker  # noqa: E402
from scripts.trading_state import TradingState  # noqa: E402

TWAP_CFG = {"execution": {"twap_enabled": True, "twap_min_size_usdt": 100.0,
                          "twap_slices": 4, "twap_interval_seconds": 0}}


def _signal(symbol="BTC/USDT", side="buy"):
    return SignalProposal(symbol=symbol, side=side, size_pct=0.05, confidence=0.75,
                          strategy_name="momentum", anomaly_type="none", anomaly_score=0.5,
                          regime_verdict_id="test1234")


def _approval(signal_id, size=0.05):
    return RiskDecision(signal_id=signal_id, decision="approve", adjusted_size_pct=size,
                        var_95=0.001, cvar_95=0.002, sharpe_ratio=2.0,
                        circuit_breaker_triggered=False, circuit_breaker_reason=None)


def _filled(symbol, order_type, side, amount, price=None, client_order_id=None):
    return {"id": client_order_id, "status": "closed", "filled": amount, "average": 100.0}


# ---------------------------------------------------------------------------
# TWAP
# ---------------------------------------------------------------------------

class TestTWAP:
    def test_twap_unreachable_without_matching_approval(self):
        exchange = MagicMock()
        fill = bot.execute_trade(exchange, MagicMock(), _approval("deadbeef"), _signal(),
                                 "BTC/USDT", 100.0, 10_000.0, dry_run=False,
                                 twap_executor=TWAPExecutor(TWAP_CFG))
        assert fill is None
        exchange.create_order.assert_not_called()

    def test_slices_never_exceed_approved_amount_and_have_own_client_ids(self):
        exchange = MagicMock()
        exchange.create_order.side_effect = _filled
        sig = _signal()
        fill = bot.execute_trade(exchange, MagicMock(), _approval(sig.signal_id), sig,
                                 "BTC/USDT", 100.0, 10_000.0, dry_run=False,
                                 twap_executor=TWAPExecutor(TWAP_CFG))
        amounts = [c.args[3] for c in exchange.create_order.call_args_list]
        ids = [c.kwargs["client_order_id"] for c in exchange.create_order.call_args_list]
        assert len(amounts) == 4 and sum(amounts) == pytest.approx(5.0)
        assert len(set(ids)) == 4 and all(i.startswith("ctb") for i in ids)
        assert fill["amount"] == pytest.approx(5.0)

    def test_rejected_first_slice_has_no_full_size_fallback(self):
        exchange = MagicMock()
        exchange.create_order.side_effect = OrderRejectedError("no")
        sig = _signal()
        fill = bot.execute_trade(exchange, MagicMock(), _approval(sig.signal_id), sig,
                                 "BTC/USDT", 100.0, 10_000.0, dry_run=False,
                                 twap_executor=TWAPExecutor(TWAP_CFG))
        assert fill is None
        assert exchange.create_order.call_count == 1

    def test_unknown_slice_reports_confirmed_fill(self):
        exchange = MagicMock()
        exchange.create_order.side_effect = [
            _filled("BTC/USDT", "market", "buy", 1.25, client_order_id="a"),
            OrderStatusUnknownError("timeout", "ctbunknown"),
        ]
        sig = _signal()
        with pytest.raises(TWAPOutcomeUnknownError) as info:
            bot.execute_trade(exchange, MagicMock(), _approval(sig.signal_id), sig,
                              "BTC/USDT", 100.0, 10_000.0, dry_run=False,
                              twap_executor=TWAPExecutor(TWAP_CFG))
        assert info.value.filled == pytest.approx(1.25)
        assert info.value.client_order_id == "ctbunknown"
        assert info.value.side == "buy" and info.value.amount == pytest.approx(5.0)

    def test_abort_stops_remaining_slices(self):
        exchange = MagicMock()
        exchange.create_order.side_effect = _filled
        result = TWAPExecutor(TWAP_CFG).execute(exchange, "BTC/USDT", "buy", 4.0, 100.0,
                                                should_abort=lambda: True)
        assert exchange.create_order.call_count == 1 and result["stopped_reason"] == "aborted"


# ---------------------------------------------------------------------------
# Sizing and order confirmation
# ---------------------------------------------------------------------------

class TestSizingAndFills:
    @pytest.mark.parametrize("factors,expected", [
        ((1.3,), 1.0),                 # bull regime cannot enlarge
        ((1.5, 1.3, 1.1), 1.0),        # research x regime x signal all capped
        ((0.5, 0.8), 0.4),
        ((float("nan"),), 0.0),
        ((-1.0,), 0.0),
    ])
    def test_post_approval_factors_only_shrink(self, factors, expected):
        assert bot.combine_size_multipliers(*factors) == pytest.approx(expected)

    def test_nan_multiplier_never_trades(self):
        exchange = MagicMock()
        sig = _signal()
        assert bot.execute_trade(exchange, MagicMock(), _approval(sig.signal_id), sig, "BTC/USDT",
                                 100.0, 10_000.0, size_multiplier=float("nan"), dry_run=False) is None
        exchange.create_order.assert_not_called()

    def test_oversized_approval_blocked(self):
        exchange = MagicMock()
        sig = _signal()
        assert bot.execute_trade(exchange, MagicMock(), _approval(sig.signal_id, size=1.5), sig,
                                 "BTC/USDT", 100.0, 10_000.0, dry_run=False) is None
        exchange.create_order.assert_not_called()

    def test_unfilled_order_is_unknown_not_assumed_filled(self):
        exchange = MagicMock()
        exchange.create_order.return_value = {"id": "1", "status": "open", "filled": 0.0}
        sig = _signal()
        with pytest.raises(OrderStatusUnknownError) as info:
            bot.execute_trade(exchange, MagicMock(), _approval(sig.signal_id), sig,
                              "BTC/USDT", 100.0, 10_000.0, dry_run=False)
        assert info.value.amount == pytest.approx(5.0) and info.value.side == "buy"

    def test_partial_close_is_unknown(self):
        exchange = MagicMock()
        exchange.create_order.return_value = {"id": "1", "status": "closed", "filled": 0.4}
        with pytest.raises(OrderStatusUnknownError):
            bot.close_position_order(exchange, MagicMock(), "BTC/USDT", "sell", 1.0, 100.0, 0.0,
                                     dry_run=False)

    def test_unknown_order_blocks_symbol_across_restart(self, tmp_path):
        state = TradingState(str(tmp_path / "s.json"))
        bot._handle_unknown_order(state, MagicMock(), "BTC/USDT", "buy", 5.0,
                                  OrderStatusUnknownError("timeout", "ctb1"))
        assert TradingState(state.path).blocked_symbols(["BTC/USDT", "ETH/USDT"]) == {"BTC/USDT"}


class TestManageExit:
    CFG = {"trading": {"take_profit_percentage": 0.04, "trailing_stop": {"percentage": 0.01}}}

    def _state(self, tmp_path, side, entry=100.0):
        s = TradingState(str(tmp_path / "s.json"))
        s.open_position("BTC/USDT", side, 1.0, entry, "sig", None)
        return s

    def test_short_take_profit_when_price_falls(self, tmp_path):
        s = self._state(tmp_path, "sell")
        exchange = MagicMock()
        exchange.create_order.side_effect = _filled
        bot._manage_exit(self.CFG, None, s, exchange, MagicMock(), "BTC/USDT",
                         s.positions["BTC/USDT"], 95.0, dry_run=False)
        assert exchange.create_order.call_args.args[2] == "buy"
        assert "BTC/USDT" not in TradingState(s.path).positions

    def test_long_trailing_stop_persists_extreme(self, tmp_path):
        s = self._state(tmp_path, "buy")
        exchange = MagicMock()
        bot._manage_exit(self.CFG, None, s, exchange, MagicMock(), "BTC/USDT",
                         s.positions["BTC/USDT"], 103.0, dry_run=False)
        exchange.create_order.assert_not_called()
        assert TradingState(s.path).positions["BTC/USDT"]["extreme_price"] == 103.0


# ---------------------------------------------------------------------------
# One cycle of run_bot against a fake exchange
# ---------------------------------------------------------------------------

def _ohlcv(n=250, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.0002, 0.003, n))
    return [[i * 300_000, c, c * 1.002, c * 0.998, c, 1000.0] for i, c in enumerate(close)]


class FakeExchange:
    def __init__(self, price=100.0, equity=10_000.0, fail=False):
        self.price, self.equity, self.fail = price, equity, fail
        self.has_credentials = True
        self.exchange = MagicMock()
        self.create_order = MagicMock(side_effect=_filled)

    def get_price(self, symbol):
        if self.fail:
            raise ExchangeDataError("down")
        return self.price

    def get_equity(self, quote, symbols, prices):
        return self.equity

    def fetch_ohlcv(self, symbol, timeframe, limit):
        assert limit >= bot.MIN_CANDLES
        return _ohlcv(limit)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """Wire run_bot to fakes; the first sleep ends the loop after one cycle."""
    for name in ("TRADING_STATE_PATH", "BOT_LOCK_FILE", "BOT_STOP_FILE",
                 "BOT_STATE_PATH", "CHART_DATA_PATH"):
        monkeypatch.setattr(bot, name, str(tmp_path / "state" / name.lower()))
    monkeypatch.setattr(bot.signal, "signal", lambda *a: None)
    monkeypatch.setattr(bot, "AIEngine", lambda cfg: None)
    monkeypatch.setattr(bot, "Notifier", lambda cfg: MagicMock())
    monkeypatch.setattr(bot, "AutoRetrainer", lambda cfg: MagicMock(should_retrain=lambda: False))
    monkeypatch.setattr(bot, "is_high_impact_window", lambda: False)
    monkeypatch.setattr(bot.RegimeDetector, "predict", lambda self, df: "bull")   # x1.3

    class FakeQM:
        def __init__(self, cfg): pass
        def get_research_signal_multiplier(self, symbol): return 1.5
    monkeypatch.setattr(bot, "QuantMindClient", FakeQM)

    def stop_after_cycle(_):
        bot._stop_requested = True
    monkeypatch.setattr(bot.time, "sleep", stop_after_cycle)

    calls = {"pipeline": 0}

    def make_orchestrator(side="buy", size=0.05):
        class Orchestrator(TradingOrchestrator):
            def run_pipeline(self, df, symbols, ai_engine=None, portfolio_state=None):
                calls["pipeline"] += 1
                self._last_signal = _signal(symbols[0], side)
                return _approval(self._last_signal.signal_id, size)
        monkeypatch.setattr(bot, "TradingOrchestrator", Orchestrator)

    def run(exchange, config=None, dry_run=False):
        cfg = {"data": {"symbols": ["BTC/USDT"], "timeframe": "5m", "lookback": 60},
               "trading": {"take_profit_percentage": 0.04, "trailing_stop": {"percentage": 0.01}},
               "risk": {"max_daily_loss_pct": 3.0, "max_drawdown_pct": 10.0}}
        cfg.update(config or {})
        monkeypatch.setattr(bot, "Exchange", lambda c: exchange)
        bot.run_bot(cfg, dry_run=dry_run)
        return TradingState(bot.TRADING_STATE_PATH)

    return types.SimpleNamespace(run=run, make_orchestrator=make_orchestrator, calls=calls)


class TestRunBotCycle:
    def test_entry_size_not_enlarged_by_regime_or_research(self, harness):
        harness.make_orchestrator()
        ex = FakeExchange()
        state = harness.run(ex)
        ex.create_order.assert_called_once()
        assert ex.create_order.call_args.args[3] == pytest.approx(10_000.0 * 0.05 / 100.0)
        assert state.positions["BTC/USDT"]["side"] == "buy"

    def test_short_entry_skipped_on_spot(self, harness):
        harness.make_orchestrator(side="sell")
        ex = FakeExchange()
        harness.run(ex)
        ex.create_order.assert_not_called()

    def test_data_failure_skips_cycle_without_orders(self, harness):
        harness.make_orchestrator()
        ex = FakeExchange(fail=True)
        harness.run(ex)
        ex.create_order.assert_not_called()
        assert harness.calls["pipeline"] == 0

    def test_open_breaker_blocks_entries_but_not_exits(self, harness, tmp_path):
        harness.make_orchestrator()
        cfg = {"risk": {"max_daily_loss_pct": 3.0, "max_drawdown_pct": 10.0}}
        cb = CircuitBreaker(cfg)
        cb.update_equity(10_000.0)
        cb.update_equity(8_000.0)                                   # latch drawdown halt
        s = TradingState(bot.TRADING_STATE_PATH)
        s.open_position("ETH/USDT", "buy", 1.0, 100.0, "sig", None)  # not in config symbols
        ex = FakeExchange(price=90.0, equity=8_000.0)                # trailing stop hit
        state = harness.run(ex)
        assert harness.calls["pipeline"] == 0
        ex.create_order.assert_called_once()
        assert ex.create_order.call_args.args[:3] == ("ETH/USDT", "market", "sell")
        assert "ETH/USDT" not in state.positions

    def test_unknown_entry_blocks_symbol(self, harness):
        harness.make_orchestrator()
        ex = FakeExchange()
        ex.create_order.side_effect = OrderStatusUnknownError("timeout", "ctbx")
        state = harness.run(ex)
        assert state.unreconciled["BTC/USDT"]["client_order_id"] == "ctbx"
        assert state.unreconciled["BTC/USDT"]["amount"] == pytest.approx(5.0)

    def test_dry_run_sends_no_orders_and_tracks_paper_equity(self, harness):
        harness.make_orchestrator()
        ex = FakeExchange()
        state = harness.run(ex, dry_run=True)
        ex.create_order.assert_not_called()
        assert state.paper_equity({"BTC/USDT": 100.0}) == pytest.approx(10_000.0)

    def test_live_without_credentials_refuses_to_start(self, harness):
        ex = FakeExchange()
        ex.has_credentials = False
        with pytest.raises(RuntimeError):
            harness.run(ex)

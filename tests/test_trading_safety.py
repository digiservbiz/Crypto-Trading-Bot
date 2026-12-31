"""Safety tests for the live trading path.

Covers the CLAUDE.md broker invariant, latched/persisted circuit breakers,
order-state integrity, dry-run resolution, and persisted trading state.
"""

import sys
import types
from unittest.mock import MagicMock

import ccxt
import numpy as np
import pandas as pd
import pytest

# bot.py imports the torch-based AIEngine; the safety logic doesn't need it.
_ai_stub = types.ModuleType("scripts.inference.ai_engine")
_ai_stub.AIEngine = object
sys.modules.setdefault("scripts.inference.ai_engine", _ai_stub)

from scripts import bot  # noqa: E402
from scripts.agents.base_agent import RiskDecision, SignalProposal  # noqa: E402
from scripts.agents.risk_analyst import RiskAnalystAgent  # noqa: E402
from scripts.agents.backtest_engineer import BacktestEngineerAgent  # noqa: E402
from scripts.exchange import (  # noqa: E402
    Exchange, ExchangeDataError, OrderRejectedError, OrderStatusUnknownError,
)
from scripts.notifier import Notifier  # noqa: E402
from scripts.trading_state import TradingState, TradingStateError  # noqa: E402


CONFIG = {
    "data": {"symbols": ["BTC/USDT", "ETH/USDT"], "timeframe": "5m", "lookback": 200},
    "exchange": {"name": "binance", "api_key": "", "secret_key": ""},
    "trading": {"take_profit_percentage": 0.04},
    "telegram": {"token": "", "chat_id": ""},
}


@pytest.fixture
def risk_path(tmp_path, monkeypatch):
    path = str(tmp_path / "trading-risk.json")
    monkeypatch.setattr("scripts.agents.risk_analyst.RISK_MEMORY_PATH", path)
    return path


def _signal(symbol="BTC/USDT", side="buy", size=0.05, confidence=0.75):
    return SignalProposal(
        symbol=symbol, side=side, size_pct=size, confidence=confidence,
        strategy_name="momentum", anomaly_type="none", anomaly_score=0.5,
        regime_verdict_id="test1234",
    )


def _approval(signal_id, size=0.05):
    return RiskDecision(
        signal_id=signal_id, decision="approve", adjusted_size_pct=size,
        var_95=0.001, cvar_95=0.002, sharpe_ratio=2.0,
        circuit_breaker_triggered=False, circuit_breaker_reason=None,
    )


def _portfolio(balance=10_000.0, peak=None, daily=0.0, weekly=0.0, positions=None, atr=1.0):
    return {
        "balance": balance, "daily_pnl_pct": daily, "weekly_pnl_pct": weekly,
        "portfolio_peak": peak if peak is not None else balance,
        "open_positions": positions or {}, "atr_ratio": atr,
    }


def _ohlcv(n=200, drift=0.0005, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + drift + rng.normal(0, 0.003, n))
    ts = np.arange(n) * 300_000
    return [[int(t), c, c * 1.002, c * 0.998, c, 1000.0] for t, c in zip(ts, close)]


def _df(n=200, **kw):
    return pd.DataFrame(_ohlcv(n, **kw), columns=["timestamp", "open", "high", "low", "close", "volume"])


# ---------------------------------------------------------------------------
# Broker invariant
# ---------------------------------------------------------------------------

class TestBrokerInvariant:
    def test_mismatched_signal_id_never_reaches_exchange(self):
        exchange = MagicMock()
        fill = bot.execute_trade(exchange, MagicMock(), _approval("deadbeef"), _signal(),
                                 "BTC/USDT", 100.0, 10_000.0, dry_run=False)
        assert fill is None
        exchange.create_order.assert_not_called()

    def test_missing_signal_never_trades_default_buy(self):
        exchange = MagicMock()
        assert bot.execute_trade(exchange, MagicMock(), _approval("abc12345"), None, "BTC/USDT",
                                 100.0, 10_000.0, dry_run=False) is None
        exchange.create_order.assert_not_called()

    def test_rejected_decision_never_reaches_exchange(self):
        exchange = MagicMock()
        sig = _signal()
        decision = _approval(sig.signal_id)
        decision.decision = "reject"
        assert bot.execute_trade(exchange, MagicMock(), decision, sig, "BTC/USDT",
                                 100.0, 10_000.0, dry_run=False) is None
        exchange.create_order.assert_not_called()

    def test_symbol_mismatch_blocked(self):
        exchange = MagicMock()
        sig = _signal(symbol="ETH/USDT")
        assert bot.execute_trade(exchange, MagicMock(), _approval(sig.signal_id), sig,
                                 "BTC/USDT", 100.0, 10_000.0, dry_run=False) is None
        exchange.create_order.assert_not_called()

    def test_dry_run_never_calls_create_order(self):
        exchange = MagicMock()
        sig = _signal()
        fill = bot.execute_trade(exchange, MagicMock(), _approval(sig.signal_id), sig,
                                 "BTC/USDT", 100.0, 10_000.0, dry_run=True)
        assert fill is not None and fill["amount"] == pytest.approx(5.0)
        exchange.create_order.assert_not_called()

    def test_approved_live_trade_sends_one_order_with_client_id(self):
        exchange = MagicMock()
        exchange.create_order.return_value = {"id": "1", "status": "closed", "filled": 5.0, "average": 100.0}
        sig = _signal()
        fill = bot.execute_trade(exchange, MagicMock(), _approval(sig.signal_id), sig,
                                 "BTC/USDT", 100.0, 10_000.0, dry_run=False)
        exchange.create_order.assert_called_once()
        client_id = exchange.create_order.call_args.kwargs["client_order_id"]
        assert client_id.startswith("ctb") and fill["client_order_id"] == client_id

    def test_research_multiplier_cannot_grow_approved_size(self):
        sig = _signal()
        fill = bot.execute_trade(MagicMock(), MagicMock(), _approval(sig.signal_id, size=0.10), sig,
                                 "BTC/USDT", 100.0, 10_000.0, size_multiplier=1.5, dry_run=True)
        assert fill["amount"] == pytest.approx(10_000.0 * 0.10 / 100.0)

    def test_research_multiplier_can_shrink_size(self):
        sig = _signal()
        fill = bot.execute_trade(MagicMock(), MagicMock(), _approval(sig.signal_id, size=0.10), sig,
                                 "BTC/USDT", 100.0, 10_000.0, size_multiplier=0.5, dry_run=True)
        assert fill["amount"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Order integrity
# ---------------------------------------------------------------------------

def _exchange_with(mock_ccxt):
    ex = Exchange.__new__(Exchange)
    ex.exchange = mock_ccxt
    ex.has_credentials = True
    return ex


class TestOrderIntegrity:
    def test_timeout_raises_status_unknown(self):
        ccxt_mock = MagicMock()
        ccxt_mock.create_order.side_effect = ccxt.RequestTimeout("timeout")
        with pytest.raises(OrderStatusUnknownError) as info:
            _exchange_with(ccxt_mock).create_order("BTC/USDT", "market", "buy", 1.0)
        assert info.value.client_order_id.startswith("ctb")

    def test_exchange_rejection_raises_rejected(self):
        ccxt_mock = MagicMock()
        ccxt_mock.create_order.side_effect = ccxt.InsufficientFunds("no money")
        with pytest.raises(OrderRejectedError):
            _exchange_with(ccxt_mock).create_order("BTC/USDT", "market", "buy", 1.0)

    def test_balance_failure_raises_instead_of_zero(self):
        ccxt_mock = MagicMock()
        ccxt_mock.fetch_balance.side_effect = ccxt.NetworkError("down")
        with pytest.raises(ExchangeDataError):
            _exchange_with(ccxt_mock).get_balance("USDT")

    def test_equity_includes_positions(self):
        ccxt_mock = MagicMock()
        ccxt_mock.fetch_balance.return_value = {"USDT": {"total": 9_000.0}, "BTC": {"total": 0.01}}
        equity = _exchange_with(ccxt_mock).get_equity("USDT", ["BTC/USDT"], {"BTC/USDT": 100_000.0})
        assert equity == pytest.approx(10_000.0)

    def test_failed_alert_does_not_lose_the_fill(self, monkeypatch):
        def boom(*a, **k):
            raise ConnectionError("telegram down")
        monkeypatch.setattr("scripts.notifier.requests.post", boom)
        notifier = Notifier({"telegram": {"token": "t", "chat_id": "c"}})
        exchange = MagicMock()
        exchange.create_order.return_value = {"id": "1", "status": "closed", "filled": 5.0, "average": 100.0}
        sig = _signal()
        fill = bot.execute_trade(exchange, notifier, _approval(sig.signal_id), sig,
                                 "BTC/USDT", 100.0, 10_000.0, dry_run=False)
        assert fill is not None and fill["amount"] == 5.0

    def test_placeholder_keys_not_treated_as_credentials(self):
        cfg = dict(CONFIG, exchange={"name": "binance", "api_key": "YOUR_LIVE_API_KEY",
                                     "secret_key": "YOUR_LIVE_SECRET_KEY"})
        assert Exchange(cfg).has_credentials is False


# ---------------------------------------------------------------------------
# Circuit breakers
# ---------------------------------------------------------------------------

class TestCircuitBreakers:
    def test_daily_loss_halt_rejects(self, risk_path):
        d = RiskAnalystAgent(CONFIG).evaluate(_signal(), _portfolio(daily=-0.04), _df())
        assert d.decision == "reject" and d.circuit_breaker_triggered
        assert "DAILY_LOSS" in d.circuit_breaker_reason

    def test_daily_halt_stays_latched_after_recovery_and_restart(self, risk_path):
        RiskAnalystAgent(CONFIG).evaluate(_signal(), _portfolio(daily=-0.04), _df())
        d = RiskAnalystAgent(CONFIG).evaluate(_signal(), _portfolio(daily=0.0), _df())
        assert d.decision == "reject" and "DAILY_LOSS" in d.circuit_breaker_reason

    def test_drawdown_halt_rejects(self, risk_path):
        d = RiskAnalystAgent(CONFIG).evaluate(_signal(), _portfolio(8_000, peak=10_000), _df())
        assert d.decision == "reject" and "MAX_DRAWDOWN" in d.circuit_breaker_reason

    def test_drawdown_halt_survives_restart_and_reset_peak(self, risk_path):
        RiskAnalystAgent(CONFIG).evaluate(_signal(), _portfolio(8_000, peak=10_000), _df())
        # After a restart the peak looks reset (balance == peak); the latch must still hold.
        d = RiskAnalystAgent(CONFIG).evaluate(_signal(), _portfolio(8_000), _df())
        assert d.decision == "reject" and "MAX_DRAWDOWN" in d.circuit_breaker_reason

    def test_manual_reset_clears_drawdown_halt(self, risk_path):
        agent = RiskAnalystAgent(CONFIG)
        agent.evaluate(_signal(), _portfolio(8_000, peak=10_000), _df())
        agent.reset_drawdown_halt("tester")
        d = RiskAnalystAgent(CONFIG).evaluate(_signal(), _portfolio(8_000), _df())
        assert "MAX_DRAWDOWN" not in (d.circuit_breaker_reason or "")

    def test_corrupt_risk_state_fails_closed(self, risk_path):
        with open(risk_path, "w") as f:
            f.write("{not json")
        d = RiskAnalystAgent(CONFIG).evaluate(_signal(), _portfolio(), _df())
        assert d.decision == "reject" and "STATE_UNREADABLE" in d.circuit_breaker_reason

    def test_correlation_spike_rejects_with_open_position(self, risk_path):
        agent = RiskAnalystAgent(CONFIG)
        agent.update_correlation(0.92)
        positions = {"ETH/USDT": {"side": "buy", "value": 500.0}}
        d = agent.evaluate(_signal(), _portfolio(positions=positions), _df())
        assert d.decision == "reject" and "CORRELATION_SPIKE" in d.circuit_breaker_reason

    def test_concentration_uses_symbol_keys(self, risk_path):
        positions = {"BTC/USDT": {"side": "buy", "value": 1_000.0}}  # 10% of 10k
        d = RiskAnalystAgent(CONFIG).evaluate(_signal(), _portfolio(positions=positions), _df())
        assert d.decision == "reject" and "CONCENTRATION_LIMIT" in d.circuit_breaker_reason

    def test_soft_breakers_combine(self, risk_path):
        hard, soft = RiskAnalystAgent(CONFIG)._check_circuit_breakers(
            daily_pnl_pct=0.0, weekly_pnl_pct=-0.06, balance=10_000, portfolio_peak=10_000,
            signal_proposal=_signal(), open_positions={}, atr_ratio=3.0,
        )
        assert hard is None and set(soft) == {"WEEKLY_REDUCTION", "VIX_SPIKE"}

    def test_weekly_reduction_lasts_after_recovery(self, risk_path):
        RiskAnalystAgent(CONFIG)._check_circuit_breakers(0.0, -0.06, 10_000, 10_000, _signal(), {}, 1.0)
        _, soft = RiskAnalystAgent(CONFIG)._check_circuit_breakers(0.0, 0.0, 10_000, 10_000, _signal(), {}, 1.0)
        assert soft == ["WEEKLY_REDUCTION"]

    def test_negative_kelly_returns_zero(self, risk_path):
        assert RiskAnalystAgent(CONFIG)._kelly_position(0.2, 0.0, 0.05) == 0.0

    def test_approved_size_never_exceeds_concentration_limit(self, risk_path):
        d = RiskAnalystAgent(CONFIG).evaluate(_signal(size=0.5, confidence=0.95), _portfolio(), _df(drift=0.002))
        assert d.adjusted_size_pct <= 0.10 + 1e-9


# ---------------------------------------------------------------------------
# Persisted trading state
# ---------------------------------------------------------------------------

class TestTradingState:
    # The equity peak and day/week baselines moved to the CircuitBreaker;
    # their restart/rollover tests live in tests/test_circuit_breaker.py.
    def test_positions_survive_restart(self, tmp_path):
        path = str(tmp_path / "state.json")
        s = TradingState(path)
        s.open_position("BTC/USDT", "buy", 0.1, 60_000.0, "sig1", "ctb1")
        s.update_extreme("BTC/USDT", 61_000.0)
        restored = TradingState(path)
        assert restored.positions["BTC/USDT"]["amount"] == 0.1
        assert restored.positions["BTC/USDT"]["extreme_price"] == 61_000.0

    def test_corrupt_state_refuses_to_load(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{oops")
        with pytest.raises(TradingStateError):
            TradingState(str(path))

    def test_malformed_position_refuses_to_load(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text('{"positions": {"BTC/USDT": {"side": "buy", "amount": "lots"}}}')
        with pytest.raises(TradingStateError):
            TradingState(str(path))

    def test_paper_equity_refuses_stale_price(self, tmp_path):
        s = TradingState(str(tmp_path / "state.json"))
        s.init_paper_cash(10_000.0)
        s.open_position("BTC/USDT", "buy", 1.0, 100.0, "sig", None)
        with pytest.raises(ValueError):
            s.paper_equity({})

    def test_paper_equity_unchanged_by_opening_position(self, tmp_path):
        s = TradingState(str(tmp_path / "state.json"))
        s.init_paper_cash(10_000.0)
        s.paper_fill("buy", 10.0, 100.0)
        s.open_position("BTC/USDT", "buy", 10.0, 100.0, "sig", None)
        assert s.paper_equity({"BTC/USDT": 100.0}) == pytest.approx(10_000.0)

    def test_unreconciled_symbol_is_blocked(self, tmp_path):
        s = TradingState(str(tmp_path / "state.json"))
        s.mark_unreconciled("BTC/USDT", "buy", 1.0, "ctb1", "timeout")
        assert TradingState(s.path).blocked_symbols(["BTC/USDT", "ETH/USDT"]) == {"BTC/USDT"}


# ---------------------------------------------------------------------------
# Data, config and backtest gates
# ---------------------------------------------------------------------------

class TestDataAndConfig:
    def test_min_candles_produce_enough_rows(self):
        df = bot._prepare_dataframe(_ohlcv(bot.MIN_CANDLES))
        assert len(df) >= 90
        assert bot._atr_ratio(df) > 0

    def test_old_lookback_of_60_produced_no_rows(self):
        assert len(bot._prepare_dataframe(_ohlcv(60))) == 0

    def test_dry_run_defaults_on(self, monkeypatch):
        monkeypatch.delenv("DRY_RUN", raising=False)
        assert bot.resolve_dry_run({}, cli_dry_run=False) is True

    def test_env_cannot_enable_live(self, monkeypatch):
        monkeypatch.setenv("DRY_RUN", "false")
        assert bot.resolve_dry_run({"dry_run": True}, cli_dry_run=False) is True

    def test_flag_and_env_force_dry_run(self, monkeypatch):
        monkeypatch.setenv("DRY_RUN", "1")
        assert bot.resolve_dry_run({"dry_run": False}, cli_dry_run=False) is True
        monkeypatch.delenv("DRY_RUN")
        assert bot.resolve_dry_run({"dry_run": False}, cli_dry_run=True) is True
        assert bot.resolve_dry_run({"dry_run": False}, cli_dry_run=False) is False

    def test_live_config_loads_symbols(self):
        import yaml
        with open("config.live.yaml") as f:
            live = yaml.safe_load(f)
        assert live["data"]["symbols"] and live["dry_run"] is False
        assert live["exchange"]["api_key"] == ""


class TestBacktestSignificance:
    def test_losing_strategy_fails_monte_carlo(self, monkeypatch):
        agent = BacktestEngineerAgent(CONFIG)
        losses = [{"return": r} for r in np.random.default_rng(0).normal(-0.01, 0.005, 40)]
        monkeypatch.setattr(agent, "_run_simulation", lambda **kw: losses)
        assert agent._run_monte_carlo(_df(300), {"strategy_type": "momentum"}) > 0.5

    def test_winning_strategy_passes_monte_carlo(self, monkeypatch):
        agent = BacktestEngineerAgent(CONFIG)
        wins = [{"return": r} for r in np.random.default_rng(0).normal(0.01, 0.005, 40)]
        monkeypatch.setattr(agent, "_run_simulation", lambda **kw: wins)
        assert agent._run_monte_carlo(_df(300), {"strategy_type": "momentum"}) < 0.05


# ---------------------------------------------------------------------------
# Backtest realism
# ---------------------------------------------------------------------------

def _flat(n=20):
    """Flat-ish prices with a little noise (a perfectly flat window has std 0)."""
    return list(100.0 + 0.1 * np.sin(np.arange(n)))


class TestBacktestRealism:
    def test_fills_at_next_bar_open_not_signal_close(self):
        agent = BacktestEngineerAgent(CONFIG)
        close = np.array(_flat() + [110.0] + [110.0] * 10)
        open_ = close.copy()
        open_[21] = 120.0  # next bar gaps up after the signal bar
        trades = agent._run_simulation(close, np.ones_like(close), "momentum", 20, 1.5,
                                       0.0, open_=open_, slippage=0.0)
        assert trades and trades[0]["entry_idx"] == 21
        assert trades[0]["entry_price"] == pytest.approx(120.0)

    def test_spot_backtest_takes_no_shorts_by_default(self):
        agent = BacktestEngineerAgent(CONFIG)
        close = np.array(_flat() + [80.0] + [80.0] * 10)
        assert agent._run_simulation(close, np.ones_like(close), "momentum", 20, 1.5, 0.001) == []
        shorts = agent._run_simulation(close, np.ones_like(close), "momentum", 20, 1.5, 0.001,
                                       allow_short=True)
        assert shorts and shorts[0]["direction"] == "short"

    def test_open_position_at_end_is_closed_not_dropped(self):
        agent = BacktestEngineerAgent(CONFIG)
        close = np.array(_flat() + [110.0, 111.0])
        trades = agent._run_simulation(close, np.ones_like(close), "momentum", 20, 1.5, 0.0)
        assert trades and trades[-1]["forced_exit"] is True

    def test_costs_include_slippage(self):
        agent = BacktestEngineerAgent(CONFIG)
        close = np.array(_flat() + [110.0] + [110.0] * 10)
        no_slip = agent._run_simulation(close, np.ones_like(close), "momentum", 20, 1.5, 0.001, slippage=0.0)
        slip = agent._run_simulation(close, np.ones_like(close), "momentum", 20, 1.5, 0.001)
        assert slip[0]["return"] < no_slip[0]["return"]

    def test_millisecond_timestamps_give_real_month_length(self):
        agent = BacktestEngineerAgent(CONFIG)
        df = _df(300)  # ccxt-style ms timestamps, 5-minute bars
        df["timestamp"] += 1_700_000_000_000
        assert agent._estimate_rows_per_month(df) == 30 * 288

    def test_threshold_is_tuned_on_training_data(self, monkeypatch):
        agent = BacktestEngineerAgent(CONFIG)
        seen = []
        real = agent._run_simulation

        def spy(**kw):
            seen.append(kw["z_threshold"])
            return real(**kw)
        monkeypatch.setattr(agent, "_run_simulation", spy)
        df = _df(400)
        agent._simulate_strategy(df.iloc[:300], df.iloc[300:], {"strategy_type": "momentum"}, 0)
        assert set(seen[:-1]) == {1.0, 1.5, 2.0, 2.5, 3.0}  # grid on train, then one test run


# ---------------------------------------------------------------------------
# VaR horizon, exposure and pairwise correlation
# ---------------------------------------------------------------------------

class TestRiskMeasures:
    def test_var_scales_with_holding_horizon(self, risk_path):
        returns = np.random.default_rng(0).normal(0, 0.002, 200)
        one_bar = dict(CONFIG, risk={"var_horizon_hours": 5 / 60})
        day = dict(CONFIG, risk={"var_horizon_hours": 24})
        v1 = RiskAnalystAgent(one_bar)._compute_var(returns, 1_000, 10_000)
        v24 = RiskAnalystAgent(day)._compute_var(returns, 1_000, 10_000)
        assert v24 == pytest.approx(v1 * np.sqrt(288), rel=1e-6)

    def test_existing_exposure_counts_toward_var(self, risk_path):
        agent = RiskAnalystAgent(CONFIG)
        df = _df(drift=0.002)
        sig = _signal(confidence=0.95)
        alone = agent.evaluate(sig, _portfolio(), df)
        crowded = agent.evaluate(
            _signal(confidence=0.95),
            _portfolio(positions={"ETH/USDT": {"side": "buy", "value": 6_000.0}}), df,
        )
        assert crowded.var_95 > alone.var_95 or crowded.decision == "reject"

    def test_correlation_only_against_held_symbols(self, risk_path):
        agent = RiskAnalystAgent(CONFIG)
        positions = {"ETH/USDT": {"side": "buy", "value": 500.0}}
        corr = {"BTC/USDT": {"ETH/USDT": 0.2, "SOL/USDT": 0.95}}
        _, _ = agent._check_circuit_breakers(0.0, 0.0, 10_000, 10_000, _signal(), positions, 1.0, corr)
        hard, _ = agent._check_circuit_breakers(0.0, 0.0, 10_000, 10_000, _signal(), positions, 1.0, corr)
        assert hard is None  # SOL isn't held, so its correlation doesn't block BTC
        corr["BTC/USDT"]["ETH/USDT"] = 0.9
        hard, _ = agent._check_circuit_breakers(0.0, 0.0, 10_000, 10_000, _signal(), positions, 1.0, corr)
        assert hard and "with ETH/USDT" in hard

    def test_pairwise_correlation_matrix_is_symmetric(self):
        rng = np.random.default_rng(0)
        base = np.cumprod(1 + rng.normal(0, 0.01, 100)) * 100
        closes = {"A": base.tolist(), "B": (base * 2).tolist()}
        m = bot._pairwise_correlations(closes)
        assert m["A"]["B"] == pytest.approx(1.0) and m["B"]["A"] == m["A"]["B"]


# ---------------------------------------------------------------------------
# Model file integrity
# ---------------------------------------------------------------------------

class TestModelIntegrity:
    def test_unrecorded_or_tampered_model_is_refused(self, tmp_path):
        from scripts.model_integrity import record_model, verify_model
        model = tmp_path / "anomaly" / "model.joblib"
        model.parent.mkdir()
        model.write_bytes(b"trusted")
        assert verify_model(str(model), str(tmp_path)) is False
        record_model(str(model), str(tmp_path))
        assert verify_model(str(model), str(tmp_path)) is True
        model.write_bytes(b"tampered")
        assert verify_model(str(model), str(tmp_path)) is False

"""CircuitBreaker (scripts/risk/circuit_breaker.py): equity-based, persisted,
latching, fail-closed. State paths are isolated per test by conftest.py."""

import json
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from scripts.risk import circuit_breaker as cb_mod
from scripts.risk.circuit_breaker import CircuitBreaker

CONFIG = {"risk": {"max_daily_loss_pct": 3.0, "max_weekly_loss_pct": 5.0, "max_drawdown_pct": 10.0}}
# A Wednesday, so day and ISO-week rollovers are independent.
T0 = datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc)


def _cb(config=CONFIG):
    return CircuitBreaker(config)


class TestEquityBasis:
    def test_buying_a_position_is_not_a_loss(self):
        """Free USDT drops from 10k to 5k when buying 5k of BTC; equity does not."""
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        pnl = cb.update_equity(10_000.0, now=T0 + timedelta(minutes=1))  # 5k cash + 5k BTC
        assert pnl["daily_pnl_pct"] == 0.0 and not cb.is_open(T0)

    def test_drawdown_measured_from_equity_peak(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        cb.update_equity(12_000.0, now=T0 + timedelta(minutes=1))
        pnl = cb.update_equity(10_700.0, now=T0 + timedelta(minutes=2))
        assert pnl["portfolio_peak"] == 12_000.0
        assert pnl["drawdown_pct"] == pytest.approx(-0.10833, abs=1e-4)
        assert "MAX_DRAWDOWN_HALT" in cb.hard_halt_reason(T0)

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), None, True])
    def test_bad_equity_raises_instead_of_trading_on_it(self, bad):
        with pytest.raises(ValueError):
            _cb().update_equity(bad, now=T0)

    def test_invalid_threshold_rejected(self):
        with pytest.raises(ValueError):
            CircuitBreaker({"risk": {"max_drawdown_pct": 0}})


class TestLatching:
    def test_daily_halt_latches_until_next_utc_day(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        cb.update_equity(9_650.0, now=T0 + timedelta(hours=1))           # -3.5%
        cb.update_equity(10_100.0, now=T0 + timedelta(hours=2))          # recovered
        assert "DAILY_LOSS_HALT" in cb.hard_halt_reason(T0 + timedelta(hours=2))
        next_day = datetime(2026, 10, 15, 0, 1, tzinfo=timezone.utc)
        cb.update_equity(10_100.0, now=next_day)
        assert cb.hard_halt_reason(next_day) is None
        assert cb.status(T0 + timedelta(hours=2))["resume_at"] == "2026-10-15T00:00:00+00:00"

    def test_day_rollover_resets_daily_baseline_only(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=datetime(2026, 10, 14, 23, 0, tzinfo=timezone.utc))
        pnl = cb.update_equity(9_600.0, now=datetime(2026, 10, 15, 0, 5, tzinfo=timezone.utc))
        assert pnl["daily_pnl_pct"] == 0.0
        assert pnl["weekly_pnl_pct"] == pytest.approx(-0.04)

    def test_weekly_reduction_lasts_one_week_after_recovery(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        cb.update_equity(9_400.0, now=T0 + timedelta(days=1))            # -6% this week
        cb.update_equity(10_500.0, now=T0 + timedelta(days=5))           # next ISO week, recovered
        assert cb.soft_breakers(T0 + timedelta(days=5)) == ["WEEKLY_REDUCTION"]
        assert cb.soft_breakers(T0 + timedelta(days=8, minutes=1)) == []

    def test_drawdown_halt_never_clears_by_itself(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        cb.update_equity(8_900.0, now=T0 + timedelta(minutes=1))
        later = T0 + timedelta(days=30)
        cb.update_equity(11_000.0, now=later)
        assert "MAX_DRAWDOWN_HALT" in cb.hard_halt_reason(later)

    def test_check_uses_stored_peak_when_caller_peak_is_reset(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        hard, _ = cb.check(0.0, 0.0, 8_800.0, 8_800.0, now=T0)
        assert hard and "MAX_DRAWDOWN_HALT" in hard

    def test_check_rejects_non_finite_inputs(self):
        with pytest.raises(ValueError):
            _cb().check(float("nan"), 0.0, 10_000.0, 10_000.0, now=T0)


class TestPersistence:
    def test_latches_and_peak_survive_restart(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        cb.update_equity(9_600.0, now=T0 + timedelta(minutes=1))         # daily halt
        restarted = _cb()
        assert "DAILY_LOSS_HALT" in restarted.hard_halt_reason(T0 + timedelta(minutes=2))
        assert restarted.status(T0)["peak_equity"] == 10_000.0
        # The day baseline survived too: same-day equity is still -4%.
        pnl = restarted.update_equity(9_600.0, now=T0 + timedelta(minutes=3))
        assert pnl["daily_pnl_pct"] == pytest.approx(-0.04)

    def test_state_file_written_atomically(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        with open(cb_mod.STATE_PATH) as f:
            assert json.load(f)["peak_equity"] == 10_000.0
        leftovers = [n for n in os.listdir(os.path.dirname(cb_mod.STATE_PATH)) if n.endswith(".tmp")]
        assert leftovers == []

    def test_persist_failure_halts_entries_until_a_save_succeeds(self):
        cb = _cb()
        with patch("scripts.risk.circuit_breaker.os.replace", side_effect=OSError("disk full")):
            cb.update_equity(10_000.0, now=T0)
        assert "STATE_PERSIST_FAILED" in cb.hard_halt_reason(T0)
        cb.update_equity(10_000.0, now=T0 + timedelta(minutes=1))
        assert cb.hard_halt_reason(T0) is None


class TestFailClosed:
    @pytest.mark.parametrize("content", ["{not json", "[]", '{"peak_equity": "high"}',
                                         '{"day": {"date": 1, "start_equity": 5}}',
                                         '{"drawdown_halt": 7}'])
    def test_unreadable_or_invalid_state_halts_all_entries(self, content):
        with open(cb_mod.STATE_PATH, "w") as f:
            f.write(content)
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        assert "STATE_UNREADABLE" in cb.hard_halt_reason(T0)
        hard, _ = cb.check(0.0, 0.0, 10_000.0, 10_000.0, now=T0)
        assert "STATE_UNREADABLE" in hard
        with open(cb_mod.STATE_PATH) as f:
            assert f.read() == content  # kept for inspection, never overwritten

    def test_reset_moves_corrupt_file_aside_and_rearms_daily_halt(self):
        with open(cb_mod.STATE_PATH, "w") as f:
            f.write("{not json")
        cb = _cb()
        cb.reset_drawdown_halt("tester", now=T0)
        assert any(n.startswith("circuit_breaker_state.json.corrupt.")
                   for n in os.listdir(os.path.dirname(cb_mod.STATE_PATH)))
        assert "DAILY_LOSS_HALT" in _cb().hard_halt_reason(T0)
        assert _cb().hard_halt_reason(T0 + timedelta(days=1)) is None


class TestManualReset:
    def test_reset_clears_drawdown_and_peak_without_relatching(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        cb.update_equity(8_800.0, now=T0 + timedelta(minutes=1))
        cb.reset_drawdown_halt("tester", now=T0 + timedelta(minutes=2))
        restarted = _cb()
        restarted.update_equity(8_800.0, now=T0 + timedelta(minutes=3))
        reason = restarted.hard_halt_reason(T0 + timedelta(minutes=3))
        assert reason is None or "MAX_DRAWDOWN" not in reason
        assert restarted.status(T0)["log"][-1]["reason"] == "MANUAL_RESET by tester"

    def test_reset_keeps_todays_daily_halt(self):
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        cb.update_equity(8_800.0, now=T0 + timedelta(minutes=1))         # daily + drawdown
        cb.reset_drawdown_halt("tester", now=T0 + timedelta(minutes=2))
        assert "DAILY_LOSS_HALT" in _cb().hard_halt_reason(T0 + timedelta(minutes=3))

    def test_reset_requires_operator(self):
        with pytest.raises(ValueError):
            _cb().reset_drawdown_halt("  ")


class TestResetScript:
    def test_refuses_while_bot_holds_lock(self, tmp_path, monkeypatch):
        import fcntl
        from scripts import reset_circuit_breaker as reset
        lock = tmp_path / "bot.lock"
        monkeypatch.setattr(reset, "BOT_LOCK_FILE", str(lock))
        with open(lock, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert reset._bot_is_running() is True
        assert reset._bot_is_running() is False

    def test_reset_clears_latched_drawdown(self, tmp_path, monkeypatch):
        from scripts import reset_circuit_breaker as reset
        cfg = tmp_path / "config.yaml"
        cfg.write_text("risk:\n  max_drawdown_pct: 10.0\n")
        cb = _cb()
        cb.update_equity(10_000.0, now=T0)
        cb.update_equity(8_800.0, now=T0)
        monkeypatch.setattr(reset, "BOT_LOCK_FILE", str(tmp_path / "bot.lock"))
        monkeypatch.setattr("sys.argv", ["reset", "--operator", "tester", "--config", str(cfg)])
        monkeypatch.setattr("builtins.input", lambda prompt: "RESET")
        reset.main()
        assert not _cb().status()["max_drawdown_halt"]

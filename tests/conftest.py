"""Shared test isolation: no test may read or write the real state files."""

import pytest


@pytest.fixture(autouse=True)
def _isolated_state_files(tmp_path, monkeypatch):
    """Point every persisted-state path at a per-test temp directory."""
    monkeypatch.setattr("scripts.risk.circuit_breaker.STATE_PATH",
                        str(tmp_path / "circuit_breaker_state.json"))
    monkeypatch.setattr("scripts.agents.risk_analyst.RISK_MEMORY_PATH",
                        str(tmp_path / "trading-risk.json"))
    monkeypatch.setattr("scripts.agents.backtest_engineer.BACKTEST_MEMORY_PATH",
                        str(tmp_path / "trading-backtests.json"))

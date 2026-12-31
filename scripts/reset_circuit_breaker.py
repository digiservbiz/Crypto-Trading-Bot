"""Manually reset a latched drawdown halt (or an unreadable circuit-breaker state lock).

The drawdown halt (risk.max_drawdown_pct of total equity below its peak) never
clears itself. After reviewing what happened, an operator runs:

    python -m scripts.reset_circuit_breaker --operator "<your name>"

The reset clears the persisted peak, so drawdown is measured from the equity
seen after the restart. It is recorded in the log in
data/circuit_breaker_state.json. An unreadable state file is moved aside to
<file>.corrupt.<timestamp> and today's daily halt is re-armed as a precaution.
Stop the bot before running this, then restart it.
"""

import argparse
import json
import os

import yaml

from scripts.agents.risk_analyst import RiskAnalystAgent
from scripts.risk.circuit_breaker import CircuitBreaker

# Same path as scripts.bot.BOT_LOCK_FILE (not imported: bot pulls in torch).
BOT_LOCK_FILE = "data/state/bot.lock"


def _bot_is_running() -> bool:
    """True if a bot process holds the single-instance lock. A running bot
    keeps its own copy of the breaker state and would overwrite the reset."""
    if not os.path.exists(BOT_LOCK_FILE):
        return False
    try:
        import fcntl
    except ImportError:
        return False
    with open(BOT_LOCK_FILE, "a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--operator", required=True, help="Who is authorising the reset")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    if _bot_is_running():
        raise SystemExit(f"The bot is running ({BOT_LOCK_FILE} is locked). Stop it first, then retry.")
    with open(args.config) as f:
        config = yaml.safe_load(f)
    breaker = CircuitBreaker(config)
    agent = RiskAnalystAgent(config, circuit_breaker=breaker)
    status = breaker.status()
    print("Current circuit breaker state:")
    print(json.dumps({k: status[k] for k in ("halted", "reason", "resume_at", "max_drawdown_halt",
                                             "state_unreadable", "peak_equity", "drawdown_pct")},
                     indent=2, default=str))
    if agent.get_risk_state().get("state_unreadable"):
        print("Risk telemetry file is unreadable and will be moved aside.")
    if input("Type RESET to clear the halt: ").strip() != "RESET":
        print("Aborted — nothing changed.")
        return
    agent.reset_drawdown_halt(args.operator)
    print("Drawdown halt cleared. A daily-loss halt, if active, still lasts until the next UTC day.")


if __name__ == "__main__":
    main()

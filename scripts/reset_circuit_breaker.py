"""Manually reset a latched drawdown halt (or an unreadable risk-state lock).

The 15% drawdown halt never clears itself. After reviewing what happened, an
operator runs:

    python -m scripts.reset_circuit_breaker --operator "<your name>"

The reset is recorded in the circuit breaker log in data/memory/trading-risk.json.
Stop the bot before running this, then restart it.
"""

import argparse
import json

import yaml

from scripts.agents.risk_analyst import RiskAnalystAgent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--operator", required=True, help="Who is authorising the reset")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    agent = RiskAnalystAgent(config)
    state = agent.get_risk_state()
    print("Current halt:", json.dumps(state.get("drawdown_halt") or state.get("state_unreadable"), default=str))
    if input("Type RESET to clear the halt: ").strip() != "RESET":
        print("Aborted — nothing changed.")
        return
    agent.reset_drawdown_halt(args.operator)
    print("Drawdown halt cleared.")


if __name__ == "__main__":
    main()

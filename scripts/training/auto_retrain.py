"""Auto-retrainer — monitors rolling win rate and triggers retraining when it drops."""
import json
import logging
import os
import subprocess
from collections import deque
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_HISTORY_PATH = "data/retrain_history.json"


class AutoRetrainer:
    """Monitors rolling win rate and triggers model retraining on degradation."""

    def __init__(self, config: Dict[str, Any]) -> None:
        training_cfg = config.get("training", {})
        self._window: int = training_cfg.get("auto_retrain_window", 50)
        self._threshold: float = training_cfg.get("auto_retrain_threshold", 0.45)
        self._history: deque = deque(maxlen=self._window)
        self._load()

    def _load(self) -> None:
        try:
            with open(_HISTORY_PATH) as f:
                data = json.load(f)
            for result in data.get("history", []):
                self._history.append(bool(result))
        except Exception:
            pass

    def _save(self) -> None:
        try:
            os.makedirs(os.path.dirname(_HISTORY_PATH), exist_ok=True)
            with open(_HISTORY_PATH, "w") as f:
                json.dump({"history": list(self._history)}, f)
        except Exception as exc:
            logger.debug("AutoRetrainer history save failed: %s", exc)

    def record_trade(self, won: bool) -> None:
        """Append a trade result to the rolling window."""
        self._history.append(bool(won))
        self._save()

    def should_retrain(self) -> bool:
        """Return True if win rate has dropped below threshold."""
        if len(self._history) < self._window:
            return False
        win_rate = sum(self._history) / len(self._history)
        return win_rate < self._threshold

    def trigger_retraining(self, config: Dict[str, Any], notifier: Optional[Any] = None) -> None:
        """Run sequential model retraining as a subprocess and notify if possible."""
        logger.warning("AutoRetrainer: win rate below threshold — triggering retraining")
        try:
            result = subprocess.run(
                ["python", "scripts/train.py", "sequential"],
                capture_output=True,
                text=True,
                timeout=3600,
            )
            if result.returncode == 0:
                logger.info("AutoRetrainer: retraining completed successfully")
                msg = "[AutoRetrainer] Model retraining completed. Win rate was below threshold."
            else:
                logger.error("AutoRetrainer: retraining failed: %s", result.stderr[:500])
                msg = f"[AutoRetrainer] Retraining failed: {result.stderr[:200]}"

            if notifier:
                try:
                    notifier.send_message(msg)
                except Exception:
                    pass
        except Exception as exc:
            logger.error("AutoRetrainer: failed to launch retraining: %s", exc)

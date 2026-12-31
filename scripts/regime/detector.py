"""Market regime detector using GaussianMixture (bull / bear / sideways)."""
import logging
import os
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_MODELS_DIR = "models"
_MODEL_PATH = "models/regime/detector.joblib"

# Component labels are assigned after fitting by sorting on mean return
_REGIME_LABELS = ["bear", "sideways", "bull"]

_POSITION_MULTIPLIERS = {
    "bull": 1.3,
    "bear": 0.5,
    "sideways": 0.8,
}


def _build_features(df: pd.DataFrame) -> np.ndarray:
    """Extract [returns, volatility, volume_change] feature matrix."""
    returns = df["close"].pct_change().fillna(0).values
    volatility = pd.Series(returns).rolling(20).std().fillna(0).values
    vol_change = df["volume"].pct_change().fillna(0).values
    return np.column_stack([returns, volatility, vol_change])


class RegimeDetector:
    """GaussianMixture-based market regime classifier."""

    def __init__(self) -> None:
        self._model: Optional[Any] = None

    def fit(self, df: pd.DataFrame) -> None:
        """Train on historical OHLCV data and persist the model."""
        from sklearn.mixture import GaussianMixture
        from joblib import dump

        X = _build_features(df)
        X = X[~np.isnan(X).any(axis=1)]

        gm = GaussianMixture(n_components=3, random_state=42, max_iter=200)
        gm.fit(X)
        self._model = gm

        os.makedirs(os.path.dirname(_MODEL_PATH), exist_ok=True)
        dump(gm, _MODEL_PATH)
        from scripts.model_integrity import record_model
        record_model(_MODEL_PATH, _MODELS_DIR)
        logger.info("Regime detector trained and saved to %s", _MODEL_PATH)

    def _load(self) -> None:
        if not os.path.exists(_MODEL_PATH):
            logger.debug("Regime detector model not found at %s", _MODEL_PATH)
            return
        # joblib files are pickles: refuse anything not in the hash manifest.
        from scripts.model_integrity import verify_model
        if not verify_model(_MODEL_PATH, _MODELS_DIR):
            return
        try:
            from joblib import load
            self._model = load(_MODEL_PATH)
            logger.info("Regime detector loaded from %s", _MODEL_PATH)
        except Exception as exc:
            logger.debug("Regime detector model not found: %s", exc)

    def predict(self, df: pd.DataFrame) -> str:
        """Classify the current market regime from the last row of df.

        Returns 'bull', 'bear', or 'sideways'. Falls back to 'sideways' on error.
        """
        if self._model is None:
            self._load()
        if self._model is None:
            return "sideways"

        try:
            X = _build_features(df)
            last_row = X[-1:][~np.isnan(X[-1:])]
            if len(last_row) == 0:
                return "sideways"
            last_row = X[-1:].reshape(1, -1)

            # Assign labels by sorting component means on returns dimension
            means = self._model.means_[:, 0]
            sorted_indices = np.argsort(means)  # bear, sideways, bull
            label_map = {sorted_indices[i]: _REGIME_LABELS[i] for i in range(3)}

            component = int(self._model.predict(last_row)[0])
            regime = label_map.get(component, "sideways")
            logger.debug("Regime prediction: component=%d regime=%s", component, regime)
            return regime
        except Exception as exc:
            logger.debug("Regime predict failed: %s", exc)
            return "sideways"

    @staticmethod
    def get_position_multiplier(regime: str) -> float:
        """Return position size multiplier for the given regime."""
        return _POSITION_MULTIPLIERS.get(regime, 0.8)

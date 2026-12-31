"""Reinforcement Learning trading agent using stable-baselines3 PPO."""
import logging
import os
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_SAVE_PATH = "models/rl/"
_OBS_WINDOW = 60
_OBS_FEATURES = 6  # close_norm, volume_norm, rsi, macd, bb_pct, volatility


def _compute_obs_features(df: pd.DataFrame) -> np.ndarray:
    """Compute [close_norm, volume_norm, rsi, macd, bb_pct, volatility] matrix."""
    close = df["close"].values.astype(float)
    volume = df["volume"].values.astype(float)

    # Normalise close and volume to [0, 1]
    c_min, c_max = close.min(), close.max()
    close_norm = (close - c_min) / (c_max - c_min + 1e-9)

    v_min, v_max = volume.min(), volume.max()
    volume_norm = (volume - v_min) / (v_max - v_min + 1e-9)

    # RSI-14
    delta = np.diff(close, prepend=close[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain).rolling(14).mean().fillna(0).values
    avg_loss = pd.Series(loss).rolling(14).mean().fillna(0).values
    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 1 - 1 / (1 + rs)  # normalised to [0, 1]

    # MACD (12-26 EMA diff, normalised by close)
    ema12 = pd.Series(close).ewm(span=12).mean().values
    ema26 = pd.Series(close).ewm(span=26).mean().values
    macd = (ema12 - ema26) / (close + 1e-9)

    # Bollinger %B
    bb_mid = pd.Series(close).rolling(20).mean().values
    bb_std = pd.Series(close).rolling(20).std().fillna(0).values
    bb_pct = (close - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-9)
    bb_pct = np.clip(bb_pct, 0.0, 1.0)

    # Volatility (20-period std of returns)
    returns = pd.Series(np.diff(close, prepend=close[0]) / (close + 1e-9))
    volatility = returns.rolling(20).std().fillna(0).values

    return np.column_stack([close_norm, volume_norm, rsi, macd, bb_pct, volatility]).astype(np.float32)


class CryptoTradingEnv:
    """Custom OpenAI Gym environment for crypto trading."""

    metadata = {"render.modes": ["human"]}

    def __init__(self, df: pd.DataFrame) -> None:
        try:
            import gymnasium as gym
            spaces = gym.spaces
        except ImportError:
            import gym
            spaces = gym.spaces

        self._features = _compute_obs_features(df)
        self._n = len(self._features)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(_OBS_WINDOW, _OBS_FEATURES),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)  # 0=hold, 1=buy, 2=sell

        self._pos: int = 0  # 0=flat, 1=long
        self._entry_price: float = 0.0
        self._step_idx: int = _OBS_WINDOW
        self._prices = df["close"].values.astype(float)

    def reset(self):
        self._pos = 0
        self._entry_price = 0.0
        self._step_idx = _OBS_WINDOW
        return self._obs()

    def _obs(self) -> np.ndarray:
        return self._features[self._step_idx - _OBS_WINDOW: self._step_idx].copy()

    def step(self, action: int):
        done = self._step_idx >= self._n - 1
        price = self._prices[self._step_idx]
        reward = 0.0

        if action == 0:  # hold
            reward = -0.01
        elif action == 1:  # buy
            if self._pos == 0:
                self._pos = 1
                self._entry_price = price
            else:
                reward = -0.1  # invalid — already long
        elif action == 2:  # sell
            if self._pos == 1:
                log_ret = float(np.log(price / self._entry_price + 1e-9))
                reward = log_ret
                self._pos = 0
                self._entry_price = 0.0
            else:
                reward = -0.1  # invalid — not long

        self._step_idx += 1
        return self._obs(), reward, done, {}

    def render(self, mode="human"):
        pass


class RLAgent:
    """PPO-based RL trading agent."""

    def __init__(self) -> None:
        self._model: Optional[Any] = None
        self._model_path: Optional[str] = None

    def train(
        self,
        df: pd.DataFrame,
        total_timesteps: int = 100_000,
        save_path: str = _DEFAULT_SAVE_PATH,
    ) -> None:
        """Train a PPO agent on the given OHLCV DataFrame and save the model."""
        try:
            from stable_baselines3 import PPO

            env = CryptoTradingEnv(df)
            self._model = PPO("MlpPolicy", env, verbose=0)
            self._model.learn(total_timesteps=total_timesteps)

            os.makedirs(save_path, exist_ok=True)
            path = os.path.join(save_path, "ppo_crypto")
            self._model.save(path)
            from scripts.model_integrity import record_model
            record_model(path + ".zip", "models")
            self._model_path = path
            logger.info("RL agent trained and saved to %s", path)
        except Exception as exc:
            logger.error("RL agent training failed: %s", exc)

    def load(self, path: str) -> None:
        """Load a saved PPO model (refused unless its hash is in the manifest)."""
        from scripts.model_integrity import verify_model
        zip_path = path if path.endswith(".zip") else path + ".zip"
        if not os.path.exists(zip_path) or not verify_model(zip_path, "models"):
            logger.debug("RL agent model %s missing or unverified — not loaded", zip_path)
            return
        try:
            from stable_baselines3 import PPO
            self._model = PPO.load(path)
            self._model_path = path
            logger.info("RL agent loaded from %s", path)
        except Exception as exc:
            logger.debug("RL agent load failed from %s: %s", path, exc)

    def _lazy_load(self) -> None:
        if self._model is None:
            default = os.path.join(_DEFAULT_SAVE_PATH, "ppo_crypto")
            self.load(default)

    def predict(self, obs_array: np.ndarray) -> int:
        """Return action (0=hold, 1=buy, 2=sell) for the given observation."""
        self._lazy_load()
        if self._model is None:
            return 0
        try:
            action, _ = self._model.predict(obs_array, deterministic=True)
            return int(action)
        except Exception as exc:
            logger.debug("RL predict failed: %s", exc)
            return 0

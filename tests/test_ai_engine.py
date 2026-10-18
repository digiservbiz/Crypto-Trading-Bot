"""AIEngine degrades gracefully and refuses unverified model files."""

import pytest

pytest.importorskip("torch")
joblib = pytest.importorskip("joblib")

from scripts.inference.ai_engine import AIEngine  # noqa: E402
from scripts.model_integrity import record_model  # noqa: E402


def _config(models_dir):
    return {
        "inference": {"models_dir": str(models_dir)},
        "models": {"model_type": "lstm", "model_selection": {"enabled": False}},
    }


def test_missing_models_degrade_to_none(tmp_path):
    engine = AIEngine(_config(tmp_path))
    assert engine.garch is None and engine.anomaly is None


def test_unverified_model_is_not_loaded(tmp_path):
    (tmp_path / "anomaly").mkdir()
    joblib.dump({"model": 1}, tmp_path / "anomaly" / "model.joblib")
    assert AIEngine(_config(tmp_path)).anomaly is None
    record_model(str(tmp_path / "anomaly" / "model.joblib"), str(tmp_path))
    assert AIEngine(_config(tmp_path)).anomaly == {"model": 1}

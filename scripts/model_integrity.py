"""SHA-256 integrity checks for model files before they are unpickled.

joblib and PyTorch Lightning checkpoints are pickle-based: loading a tampered
file can execute arbitrary code. Training scripts record each saved model's
hash in <models_dir>/manifest.json, and the inference engine refuses to load
any file whose hash is missing from the manifest or does not match.

Manifest format:
    {"anomaly/model.joblib": "<sha256 hex>", "lstm/BTC_USDT_model.ckpt": "<sha256 hex>"}

To approve models trained before this check existed (only for files you trust):
    python -m scripts.model_integrity --record-all
"""

import argparse
import hashlib
import json
import logging
import os
from typing import Dict

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_path(models_dir: str) -> str:
    return os.path.join(models_dir, MANIFEST_NAME)


def _load_manifest(models_dir: str) -> Dict[str, str]:
    path = _manifest_path(models_dir)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _key(path: str, models_dir: str) -> str:
    return os.path.relpath(os.path.abspath(path), os.path.abspath(models_dir)).replace(os.sep, "/")


def record_model(path: str, models_dir: str) -> None:
    """Record a freshly trained model's hash in the manifest (atomic write)."""
    manifest = _load_manifest(models_dir)
    manifest[_key(path, models_dir)] = _sha256(path)
    os.makedirs(models_dir, exist_ok=True)
    tmp = _manifest_path(models_dir) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    os.replace(tmp, _manifest_path(models_dir))
    logger.info("Recorded model hash for %s", path)


def verify_model(path: str, models_dir: str) -> bool:
    """True only if the file's hash matches its manifest entry."""
    try:
        expected = _load_manifest(models_dir).get(_key(path, models_dir))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Model manifest unreadable (%s) — refusing to load %s", exc, path)
        return False
    if expected is None:
        logger.error(
            "Model %s is not in %s — refusing to load. If you trust it, run "
            "`python -m scripts.model_integrity --record-all`.", path, MANIFEST_NAME,
        )
        return False
    if _sha256(path) != expected:
        logger.error("Model %s hash mismatch — file changed since training; refusing to load", path)
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--record-all", action="store_true",
                        help="Record hashes for every .joblib/.ckpt/.zip file under models-dir")
    args = parser.parse_args()
    if not args.record_all:
        parser.print_help()
        return
    for root, _, files in os.walk(args.models_dir):
        for name in files:
            if name.endswith((".joblib", ".ckpt", ".zip")):
                path = os.path.join(root, name)
                record_model(path, args.models_dir)
                print("recorded", path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

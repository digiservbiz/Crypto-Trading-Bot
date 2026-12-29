"""Download historical OHLCV data from Binance for model training.

Fetches candles for every symbol in config.yaml and saves each to
data/<SYMBOL>.csv (e.g. data/BTC_USDT.csv).  Existing files are
extended rather than overwritten — the script appends any candles
newer than the last saved timestamp, so it is safe to re-run.

Usage:
    # Default: 18 months back for all symbols in config.yaml
    python -m scripts.download_data

    # Custom date range
    python -m scripts.download_data --since 2023-01-01 --until 2024-07-01

    # Single symbol, 12 months
    python -m scripts.download_data --symbol BTC/USDT --months 12

    # Dry-run: show what would be fetched without writing files
    python -m scripts.download_data --dry-run
"""

import argparse
import logging
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import ccxt
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Candles per API call (Binance max is 1000)
_BATCH_SIZE = 1000
# Seconds to wait between batches (avoid rate limits)
_SLEEP_BETWEEN_BATCHES = 0.4
# Seconds to wait after a rate-limit error before retrying
_SLEEP_ON_RATELIMIT = 10
_MAX_RETRIES = 5


def _symbol_to_filename(symbol: str) -> str:
    """'BTC/USDT' → 'BTC_USDT.csv'"""
    return symbol.replace("/", "_") + ".csv"


def _load_existing(path: Path) -> Optional[pd.DataFrame]:
    """Load an existing CSV; return None if it doesn't exist or is empty."""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, parse_dates=["timestamp"])
        if df.empty:
            return None
        return df
    except Exception as exc:
        logger.warning("Could not read %s: %s — will re-download", path, exc)
        return None


def _fetch_ohlcv_paginated(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    since_ms: int,
    until_ms: int,
) -> pd.DataFrame:
    """Fetch all candles between since_ms and until_ms with pagination."""
    all_rows = []
    cursor = since_ms
    retries = 0

    while cursor < until_ms:
        try:
            bars = exchange.fetch_ohlcv(
                symbol, timeframe, since=cursor, limit=_BATCH_SIZE
            )
        except ccxt.RateLimitExceeded:
            retries += 1
            if retries > _MAX_RETRIES:
                logger.error("Rate limit exceeded too many times — aborting %s", symbol)
                break
            logger.warning("Rate limit hit, sleeping %ds …", _SLEEP_ON_RATELIMIT)
            time.sleep(_SLEEP_ON_RATELIMIT)
            continue
        except ccxt.NetworkError as exc:
            retries += 1
            if retries > _MAX_RETRIES:
                logger.error("Network error after %d retries: %s", _MAX_RETRIES, exc)
                break
            logger.warning("Network error (%s), retrying in 5s …", exc)
            time.sleep(5)
            continue

        retries = 0  # reset on success

        if not bars:
            break

        # Filter out candles beyond until_ms
        bars = [b for b in bars if b[0] < until_ms]
        if not bars:
            break

        all_rows.extend(bars)
        cursor = bars[-1][0] + 1  # start next batch one ms after last candle

        fetched_dt = datetime.fromtimestamp(bars[-1][0] / 1000, tz=timezone.utc)
        logger.info(
            "  %s — %d candles fetched so far, latest: %s",
            symbol,
            len(all_rows),
            fetched_dt.strftime("%Y-%m-%d %H:%M"),
        )

        time.sleep(_SLEEP_BETWEEN_BATCHES)

    if not all_rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    # Convert ms timestamps → readable datetime strings (matches sample_ohlcv.csv format)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    df.drop_duplicates("timestamp", inplace=True)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def download_symbol(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    data_dir: Path,
    since_ms: int,
    until_ms: int,
    dry_run: bool = False,
) -> int:
    """Download (or extend) data for one symbol. Returns rows written."""
    out_path = data_dir / _symbol_to_filename(symbol)

    # Check existing data so we only fetch what's missing
    existing = _load_existing(out_path)
    if existing is not None:
        last_ts = pd.to_datetime(existing["timestamp"]).max()
        last_ms = int(last_ts.timestamp() * 1000)
        if last_ms >= until_ms:
            logger.info("%s — already up to date (%s)", symbol, last_ts)
            return 0
        # Only fetch candles newer than what we have
        fetch_since = last_ms + 1
        logger.info(
            "%s — extending from %s", symbol, last_ts.strftime("%Y-%m-%d %H:%M")
        )
    else:
        fetch_since = since_ms
        logger.info(
            "%s — fresh download from %s",
            symbol,
            datetime.fromtimestamp(since_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d"),
        )

    if dry_run:
        start_dt = datetime.fromtimestamp(fetch_since / 1000, tz=timezone.utc)
        end_dt = datetime.fromtimestamp(until_ms / 1000, tz=timezone.utc)
        days = (end_dt - start_dt).days
        candles_est = days * 24 * 60 // _timeframe_minutes(timeframe)
        logger.info(
            "[DRY RUN] Would fetch ~%d %s candles for %s (%s → %s)",
            candles_est, timeframe, symbol,
            start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"),
        )
        return 0

    new_df = _fetch_ohlcv_paginated(exchange, symbol, timeframe, fetch_since, until_ms)

    if new_df.empty:
        logger.warning("%s — no new candles returned", symbol)
        return 0

    if existing is not None:
        # Convert existing timestamps to same string format before concat
        existing["timestamp"] = pd.to_datetime(existing["timestamp"]).dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined.drop_duplicates("timestamp", inplace=True)
        combined.sort_values("timestamp", inplace=True)
        combined.reset_index(drop=True, inplace=True)
    else:
        combined = new_df

    combined.to_csv(out_path, index=False)
    logger.info(
        "%s — saved %d rows to %s (+%d new)",
        symbol, len(combined), out_path, len(new_df),
    )
    return len(new_df)


def _timeframe_minutes(timeframe: str) -> int:
    """'5m' → 5, '1h' → 60, '1d' → 1440"""
    unit = timeframe[-1]
    value = int(timeframe[:-1])
    return value * {"m": 1, "h": 60, "d": 1440}.get(unit, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Binance OHLCV data for model training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--symbol",
        default=None,
        help="Single symbol to download (e.g. BTC/USDT). Defaults to all in config.",
    )
    parser.add_argument(
        "--months",
        type=int,
        default=18,
        help="How many months of history to download (default: 18)",
    )
    parser.add_argument(
        "--since",
        default=None,
        help="Start date override, e.g. 2023-01-01 (overrides --months)",
    )
    parser.add_argument(
        "--until",
        default=None,
        help="End date override, e.g. 2024-07-01 (default: now)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be fetched without writing files",
    )
    args = parser.parse_args()

    # Load config
    try:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.error("Config file not found: %s", args.config)
        sys.exit(1)

    timeframe = config["data"]["timeframe"]
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    symbols = [args.symbol] if args.symbol else config["data"]["symbols"]

    # Resolve date range
    now = datetime.now(tz=timezone.utc)
    if args.until:
        until_dt = datetime.fromisoformat(args.until).replace(tzinfo=timezone.utc)
    else:
        until_dt = now

    if args.since:
        since_dt = datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc)
    else:
        since_dt = until_dt - timedelta(days=args.months * 30)

    since_ms = int(since_dt.timestamp() * 1000)
    until_ms = int(until_dt.timestamp() * 1000)

    logger.info(
        "Downloading %s candles for %s from %s to %s",
        timeframe,
        symbols,
        since_dt.strftime("%Y-%m-%d"),
        until_dt.strftime("%Y-%m-%d"),
    )

    # Connect to Binance (no API key needed for public market data)
    exchange = ccxt.binance({"enableRateLimit": True})

    total_new = 0
    for symbol in symbols:
        try:
            new_rows = download_symbol(
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                data_dir=data_dir,
                since_ms=since_ms,
                until_ms=until_ms,
                dry_run=args.dry_run,
            )
            total_new += new_rows
        except Exception as exc:
            logger.error("Failed to download %s: %s", symbol, exc)

    if not args.dry_run:
        logger.info("Done. %d new candles written across %d symbol(s).", total_new, len(symbols))
        logger.info("")
        logger.info("Next steps:")
        logger.info("  python scripts/train.py garch")
        logger.info("  python scripts/train.py anomaly")
        logger.info("  python scripts/train.py sequential")


if __name__ == "__main__":
    main()

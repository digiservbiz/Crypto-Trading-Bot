"""High-impact scheduled event filter — pauses trading around CPI, FOMC, futures settlement."""
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any

# FOMC meeting dates (UTC approximate — 14:00 ET = 19:00 UTC)
_FOMC_DATES = [
    # 2025
    datetime(2025, 1, 29, 19, 0, tzinfo=timezone.utc),
    datetime(2025, 3, 19, 18, 0, tzinfo=timezone.utc),
    datetime(2025, 5, 7, 18, 0, tzinfo=timezone.utc),
    datetime(2025, 6, 18, 18, 0, tzinfo=timezone.utc),
    datetime(2025, 7, 30, 18, 0, tzinfo=timezone.utc),
    datetime(2025, 9, 17, 18, 0, tzinfo=timezone.utc),
    datetime(2025, 10, 29, 18, 0, tzinfo=timezone.utc),
    datetime(2025, 12, 10, 19, 0, tzinfo=timezone.utc),
    # 2026
    datetime(2026, 1, 28, 19, 0, tzinfo=timezone.utc),
    datetime(2026, 3, 18, 18, 0, tzinfo=timezone.utc),
    datetime(2026, 4, 29, 18, 0, tzinfo=timezone.utc),
    datetime(2026, 6, 17, 18, 0, tzinfo=timezone.utc),
    datetime(2026, 7, 29, 18, 0, tzinfo=timezone.utc),
    datetime(2026, 9, 16, 18, 0, tzinfo=timezone.utc),
    datetime(2026, 10, 28, 18, 0, tzinfo=timezone.utc),
    datetime(2026, 12, 9, 19, 0, tzinfo=timezone.utc),
]


def _last_friday_of_month(year: int, month: int) -> datetime:
    """Return the last Friday of the given month at 08:00 UTC."""
    import calendar
    last_day = calendar.monthrange(year, month)[1]
    dt = datetime(year, month, last_day, 8, 0, tzinfo=timezone.utc)
    # Roll back to Friday (weekday=4)
    while dt.weekday() != 4:
        dt -= timedelta(days=1)
    return dt


def _build_quarterly_settlements(years=(2025, 2026)) -> list:
    """Return Binance quarterly futures settlement dates (last Friday of Mar/Jun/Sep/Dec)."""
    dates = []
    for year in years:
        for month in (3, 6, 9, 12):
            dates.append(_last_friday_of_month(year, month))
    return dates


def _get_all_events() -> list:
    """Build the full list of high-impact events as (name, datetime) tuples."""
    events = []

    # CPI: 13th of each month at 13:30 UTC (8:30 ET)
    now = datetime.now(timezone.utc)
    for month_offset in range(-1, 13):
        m = (now.month + month_offset - 1) % 12 + 1
        y = now.year + (now.month + month_offset - 1) // 12
        try:
            events.append(("US CPI", datetime(y, m, 13, 13, 30, tzinfo=timezone.utc)))
        except ValueError:
            pass

    for dt in _FOMC_DATES:
        events.append(("FOMC Meeting", dt))

    for dt in _build_quarterly_settlements():
        events.append(("Binance Quarterly Settlement", dt))

    return events


def is_high_impact_window(pause_minutes: int = 30) -> bool:
    """Return True if the current time is within pause_minutes of a high-impact event."""
    now = datetime.now(timezone.utc)
    window = timedelta(minutes=pause_minutes)
    for _name, event_dt in _get_all_events():
        if abs((now - event_dt).total_seconds()) <= window.total_seconds():
            return True
    return False


def get_next_event() -> Optional[Dict[str, Any]]:
    """Return the next upcoming high-impact event as {name, datetime}."""
    now = datetime.now(timezone.utc)
    future = [(name, dt) for name, dt in _get_all_events() if dt > now]
    if not future:
        return None
    name, dt = min(future, key=lambda x: x[1])
    return {"name": name, "datetime": dt}

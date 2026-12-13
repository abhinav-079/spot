"""Persistent daily rate limiter for Serper social media keyword searches."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple
import json
import os
import threading


DEFAULT_QUOTA_FILE = Path(__file__).resolve().parent.parent / ".serper_quota.json"
_LOCK = threading.Lock()


class SerperQuotaExceededError(RuntimeError):
    """Raised when the global daily Serper search limit has been reached."""


def get_daily_limit() -> int:
    try:
        return max(1, int(os.getenv("SERPER_DAILY_LIMIT", "1000")))
    except ValueError:
        return 1000


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _read_state(quota_file: Path) -> Tuple[str, int]:
    today = _today_utc()
    if not quota_file.exists():
        return today, 0
    try:
        data = json.loads(quota_file.read_text(encoding="utf-8"))
        if data.get("date") == today:
            return today, int(data.get("count", 0))
    except Exception:
        pass
    return today, 0


def get_serper_quota_status(
    quota_file: Optional[Path] = None,
) -> Tuple[int, int, bool]:
    """Return (used_today, daily_limit, is_exhausted)."""
    target = quota_file or DEFAULT_QUOTA_FILE
    limit = get_daily_limit()
    with _LOCK:
        _, count = _read_state(target)
    return count, limit, count >= limit


def consume_serper_quota(
    calls: int = 1,
    quota_file: Optional[Path] = None,
) -> int:
    """Atomically check and increment daily Serper usage; raises if limit reached."""
    target = quota_file or DEFAULT_QUOTA_FILE
    limit = get_daily_limit()
    with _LOCK:
        today, count = _read_state(target)
        if count + calls > limit:
            raise SerperQuotaExceededError(
                f"Daily social media search limit ({limit:,}/day) reached. "
                "Keyword search across social apps is paused until tomorrow UTC; "
                "YouTube Search remains available."
            )
        new_count = count + calls
        target.write_text(
            json.dumps({"date": today, "count": new_count}),
            encoding="utf-8",
        )
        return new_count

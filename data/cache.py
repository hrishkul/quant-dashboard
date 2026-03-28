"""
Data cache — file-system-based parquet caching layer.

Caches are keyed on (ticker, start, end) and expire after CACHE_EXPIRY_HOURS.
"""

import hashlib
import time
from pathlib import Path

import pandas as pd

from config import settings


def _cache_key(label: str, start: str, end: str) -> str:
    """Generate a deterministic cache filename."""
    raw = f"{label}_{start}_{end}"
    h = hashlib.md5(raw.encode()).hexdigest()[:12]
    return f"{label.replace(' ', '_')}_{h}.parquet"


def get_cached(label: str, start: str, end: str) -> pd.DataFrame | None:
    """Return cached DataFrame if it exists and is fresh, else None."""
    path = settings.cache_path / _cache_key(label, start, end)
    if not path.exists():
        return None
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    if age_hours > settings.CACHE_EXPIRY_HOURS:
        path.unlink(missing_ok=True)
        return None
    return pd.read_parquet(path)


def set_cached(label: str, start: str, end: str, df: pd.DataFrame) -> None:
    """Persist a DataFrame to the parquet cache."""
    path = settings.cache_path / _cache_key(label, start, end)
    df.to_parquet(path, engine="pyarrow")


def clear_cache() -> int:
    """Remove all cached files. Returns count of files deleted."""
    count = 0
    for f in settings.cache_path.glob("*.parquet"):
        f.unlink()
        count += 1
    return count

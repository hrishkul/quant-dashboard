"""
Data fetchers — wrappers around yfinance and FRED.

All fetchers integrate with the cache layer so repeated calls
for the same data window are fast and offline-friendly.

Improvements over original:
  • Normalizes tickers before yfinance calls (dots→hyphens, etc.)
  • Retries with exponential backoff for transient network errors
  • Bulk download path for multiple tickers
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from config import settings
from data.cache import get_cached, set_cached
from data.ticker_utils import normalize_ticker, normalize_tickers

logger = logging.getLogger(__name__)
_YF_CONFIGURED = False


def _configure_yfinance() -> None:
    """
    Configure yfinance runtime once per process.

    Ensures the timezone/cache DB lives in a writable project directory.
    This avoids OperationalError("unable to open database file") seen when
    yfinance uses a default location that is unavailable in some environments.
    """
    global _YF_CONFIGURED
    if _YF_CONFIGURED:
        return

    try:
        yf_cache_dir = Path(settings.cache_path) / "yfinance"
        yf_cache_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(yf, "set_tz_cache_location"):
            yf.set_tz_cache_location(str(yf_cache_dir))
    except Exception as e:
        logger.warning("Could not initialize yfinance cache dir: %s", e)

    # Keep yfinance download failures from flooding app logs.
    yf_logger = logging.getLogger("yfinance")
    yf_logger.setLevel(logging.CRITICAL)
    yf_logger.propagate = False
    if not yf_logger.handlers:
        yf_logger.addHandler(logging.NullHandler())

    _YF_CONFIGURED = True


# ── Retry configuration ────────────────────────────────────────

# Retry on network-related errors that yfinance surfaces
_RETRYABLE_ERRORS = (
    ConnectionError,
    TimeoutError,
    OSError,         # includes socket.gaierror (DNS resolution)
)


# ── Yahoo Finance ───────────────────────────────────────────────


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(_RETRYABLE_ERRORS),
    reraise=True,
)
def _yf_download_single(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download price data for a single ticker with retry logic."""
    _configure_yfinance()
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )
    return raw


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(_RETRYABLE_ERRORS),
    reraise=True,
)
def _yf_download_bulk(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download price data for multiple tickers in one call with retry logic."""
    _configure_yfinance()
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    return raw


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(_RETRYABLE_ERRORS),
    reraise=True,
)
def _yf_get_ticker(ticker: str) -> yf.Ticker:
    """Construct a yfinance ticker object with retry."""
    _configure_yfinance()
    return yf.Ticker(ticker)


def get_price_data(
    ticker: str,
    start: str | date = "2020-01-01",
    end: str | date | None = None,
) -> pd.DataFrame:
    """
    Fetch adjusted close prices for a single ticker.

    Normalizes the ticker before fetching (e.g. BRK.B → BRK-B).

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (e.g. "AAPL", "BRK.B").
    start : str or date
        Start date.
    end : str, date, or None
        End date.  Defaults to today.

    Returns
    -------
    DataFrame
        Single-column DataFrame with DatetimeIndex, column = normalized ticker.
    """
    # Normalize ticker for yfinance compatibility
    normalized = normalize_ticker(ticker)
    start_str = str(start)
    end_str = str(end) if end else str(date.today())

    # Check cache first (use normalized ticker as key)
    cached = get_cached(normalized, start_str, end_str)
    if cached is not None:
        logger.debug("Cache hit for %s", normalized)
        return cached

    logger.info("Downloading %s  %s → %s", normalized, start_str, end_str)
    raw = _yf_download_single(normalized, start_str, end_str)

    if raw.empty:
        raise ValueError(
            f"No data returned for ticker '{normalized}' "
            f"(original: '{ticker}'). Possibly delisted or invalid."
        )

    # yfinance may return MultiIndex columns; flatten
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Close"]].rename(columns={"Close": normalized})
    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "Date"

    set_cached(normalized, start_str, end_str, df)
    return df


def get_portfolio_data(
    tickers: list[str],
    start: str | date = "2020-01-01",
    end: str | date | None = None,
) -> pd.DataFrame:
    """
    Fetch aligned adjusted-close prices for multiple tickers.

    Uses bulk download for efficiency when fetching many tickers.
    Normalizes all tickers before fetching.

    Parameters
    ----------
    tickers : list of str
        List of ticker symbols.
    start, end : str or date
        Date window.

    Returns
    -------
    DataFrame
        Columns = normalized tickers, index = aligned DatetimeIndex.
    """
    if not tickers:
        raise ValueError("No tickers provided.")

    # Normalize all tickers
    normalized = normalize_tickers(tickers)
    start_str = str(start)
    end_str = str(end) if end else str(date.today())

    # Check which tickers are cached
    cached_frames: list[pd.DataFrame] = []
    uncached: list[str] = []

    for t in normalized:
        c = get_cached(t, start_str, end_str)
        if c is not None:
            cached_frames.append(c)
        else:
            uncached.append(t)

    # Fetch uncached tickers
    if uncached:
        if len(uncached) == 1:
            # Single ticker — use single download
            frame = get_price_data(uncached[0], start, end)
            cached_frames.append(frame)
        else:
            # Bulk download for efficiency
            logger.info(
                "Bulk downloading %d tickers: %s",
                len(uncached),
                ", ".join(uncached[:10]) + ("..." if len(uncached) > 10 else ""),
            )
            raw = _yf_download_bulk(uncached, start_str, end_str)

            if raw.empty:
                raise ValueError(
                    f"No data returned for any of: {uncached}"
                )

            # Parse bulk download result
            for t in uncached:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        # group_by="ticker" gives MultiIndex (ticker, field)
                        if t in raw.columns.get_level_values(0):
                            col_data = raw[t]["Close"].dropna()
                        else:
                            logger.warning("No data for %s in bulk download", t)
                            continue
                    else:
                        # Single ticker returned without MultiIndex
                        col_data = raw["Close"].dropna()

                    if col_data.empty:
                        logger.warning("Empty data for %s, skipping", t)
                        continue

                    df = col_data.to_frame(name=t)
                    df.index = pd.DatetimeIndex(df.index)
                    df.index.name = "Date"
                    set_cached(t, start_str, end_str, df)
                    cached_frames.append(df)
                except Exception as e:
                    logger.warning("Failed to extract %s from bulk: %s", t, e)

    if not cached_frames:
        raise ValueError("No valid price data found for any ticker.")

    merged = pd.concat(cached_frames, axis=1, join="inner")

    if merged.empty:
        raise ValueError("Merged price DataFrame is empty after alignment.")

    # Forward-fill tiny gaps, then drop any remaining NaN rows
    merged = merged.ffill().dropna()
    return merged


# ── FRED ────────────────────────────────────────────────────────


def get_fred_series(
    series_id: str,
    start: str | date = "2020-01-01",
    end: str | date | None = None,
) -> pd.Series:
    """
    Fetch a FRED time-series (e.g. "DGS10" for 10-yr yield).

    Requires FRED_API_KEY to be set in the environment / .env file.

    Parameters
    ----------
    series_id : str
        FRED series identifier.
    start, end : str or date
        Date window.

    Returns
    -------
    Series
        Values indexed by date.

    Raises
    ------
    RuntimeError
        If FRED_API_KEY is not configured.
    """
    if not settings.FRED_API_KEY:
        raise RuntimeError(
            "FRED_API_KEY is not set. Add it to your .env file or environment."
        )

    start_str = str(start)
    end_str = str(end) if end else str(date.today())

    # Check cache
    label = f"FRED_{series_id}"
    cached = get_cached(label, start_str, end_str)
    if cached is not None:
        return cached.iloc[:, 0]

    from fredapi import Fred

    fred = Fred(api_key=settings.FRED_API_KEY)
    data = fred.get_series(series_id, observation_start=start_str, observation_end=end_str)

    if data is None or data.empty:
        raise ValueError(f"No FRED data returned for series '{series_id}'.")

    df = data.to_frame(name=series_id)
    set_cached(label, start_str, end_str, df)
    return data


def _to_float(value: Any) -> float | None:
    """Best-effort conversion to float."""
    try:
        if value is None:
            return None
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_esg_payload(ticker_obj: yf.Ticker) -> dict[str, Any]:
    """Extract ESG values from yfinance sustainability/info payloads."""
    payload: dict[str, Any] = {}

    # Primary source: sustainability table
    try:
        sustainability = ticker_obj.sustainability
        if isinstance(sustainability, pd.DataFrame) and not sustainability.empty:
            if "Value" in sustainability.columns:
                payload.update(sustainability["Value"].to_dict())
            elif sustainability.shape[1] >= 1:
                payload.update(sustainability.iloc[:, 0].to_dict())
    except Exception:
        # Some tickers simply do not provide ESG data
        pass

    # Fallback source: ticker.info
    try:
        info = ticker_obj.info or {}
        if isinstance(info, dict):
            payload.update(info)
    except Exception:
        pass

    return payload


def get_esg_data(ticker: str) -> dict[str, Any]:
    """
    Fetch ESG snapshot for a single ticker and cache it.

    Returns a normalized payload with E/S/G/total scores where available.
    """
    normalized = normalize_ticker(ticker)
    cache_key = f"ESG_{normalized}"
    cache_window = str(date.today())

    cached = get_cached(cache_key, cache_window, cache_window)
    if cached is not None and not cached.empty:
        row = cached.iloc[0]
        return {
            "ticker": normalized,
            "environment_score": _to_float(row.get("environment_score")),
            "social_score": _to_float(row.get("social_score")),
            "governance_score": _to_float(row.get("governance_score")),
            "total_esg": _to_float(row.get("total_esg")),
            "highest_controversy": _to_float(row.get("highest_controversy")),
            "esg_performance": row.get("esg_performance"),
            "peer_group": row.get("peer_group"),
            "rating_year": _to_float(row.get("rating_year")),
            "rating_month": _to_float(row.get("rating_month")),
            "source": "cache",
            "as_of": row.get("as_of"),
        }

    ticker_obj = _yf_get_ticker(normalized)
    raw = _extract_esg_payload(ticker_obj)

    result = {
        "ticker": normalized,
        "environment_score": _to_float(raw.get("environmentScore")),
        "social_score": _to_float(raw.get("socialScore")),
        "governance_score": _to_float(raw.get("governanceScore")),
        "total_esg": _to_float(raw.get("totalEsg")),
        "highest_controversy": _to_float(raw.get("highestControversy")),
        "esg_performance": raw.get("esgPerformance"),
        "peer_group": raw.get("peerGroup"),
        "rating_year": _to_float(raw.get("ratingYear")),
        "rating_month": _to_float(raw.get("ratingMonth")),
        "source": "yfinance",
        "as_of": datetime.now(timezone.utc).isoformat(),
    }

    if all(result[k] is None for k in (
        "environment_score",
        "social_score",
        "governance_score",
        "total_esg",
    )):
        raise ValueError(f"No ESG data available for ticker '{normalized}'.")

    set_cached(cache_key, cache_window, cache_window, pd.DataFrame([result]))
    return result


def get_esg_data_bulk(tickers: list[str]) -> list[dict[str, Any]]:
    """Fetch ESG snapshots for multiple tickers."""
    if not tickers:
        raise ValueError("No tickers provided.")

    normalized = normalize_tickers(tickers)
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    for ticker in normalized:
        try:
            results.append(get_esg_data(ticker))
        except Exception as exc:
            errors.append(f"{ticker}: {exc}")

    if not results:
        raise ValueError("; ".join(errors) if errors else "No ESG data available.")

    return results


def get_live_price(ticker: str) -> dict[str, Any]:
    """
    Fetch latest quote snapshot for a ticker.

    Uses yfinance fast_info when available, with history fallback.
    """
    normalized = normalize_ticker(ticker)
    minute_bucket = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")
    cache_key = f"LIVE_{normalized}"

    cached = get_cached(cache_key, minute_bucket, minute_bucket)
    if cached is not None and not cached.empty:
        row = cached.iloc[0]
        return {
            "ticker": normalized,
            "last_price": _to_float(row.get("last_price")),
            "previous_close": _to_float(row.get("previous_close")),
            "change": _to_float(row.get("change")),
            "change_pct": _to_float(row.get("change_pct")),
            "currency": row.get("currency"),
            "market_state": row.get("market_state"),
            "as_of": row.get("as_of"),
            "source": "cache",
        }

    ticker_obj = _yf_get_ticker(normalized)

    fast_info: dict[str, Any] = {}
    try:
        fi = ticker_obj.fast_info
        if fi:
            fast_info = dict(fi)
    except Exception:
        fast_info = {}

    last_price = _to_float(fast_info.get("lastPrice"))
    prev_close = _to_float(fast_info.get("previousClose"))
    currency = fast_info.get("currency")
    market_state = fast_info.get("marketState")
    as_of = datetime.now(timezone.utc).isoformat()

    if last_price is None:
        intraday = ticker_obj.history(period="2d", interval="1m", auto_adjust=False)
        if intraday is not None and not intraday.empty:
            last_price = _to_float(intraday["Close"].iloc[-1])
            if prev_close is None and len(intraday) > 1:
                prev_close = _to_float(intraday["Close"].iloc[-2])
            ts = intraday.index[-1]
            as_of = ts.isoformat() if hasattr(ts, "isoformat") else as_of

    if last_price is None:
        daily = ticker_obj.history(period="5d", interval="1d", auto_adjust=False)
        if daily is not None and not daily.empty:
            last_price = _to_float(daily["Close"].iloc[-1])
            if prev_close is None and len(daily) > 1:
                prev_close = _to_float(daily["Close"].iloc[-2])
            ts = daily.index[-1]
            as_of = ts.isoformat() if hasattr(ts, "isoformat") else as_of

    if last_price is None:
        raise ValueError(f"No live price data returned for ticker '{normalized}'.")

    if prev_close is None:
        prev_close = last_price

    change = last_price - prev_close
    change_pct = (change / prev_close) * 100 if prev_close else 0.0

    result = {
        "ticker": normalized,
        "last_price": float(last_price),
        "previous_close": float(prev_close),
        "change": float(change),
        "change_pct": float(change_pct),
        "currency": currency,
        "market_state": market_state,
        "as_of": as_of,
        "source": "yfinance",
    }
    set_cached(cache_key, minute_bucket, minute_bucket, pd.DataFrame([result]))
    return result


def get_live_prices(tickers: list[str]) -> list[dict[str, Any]]:
    """Fetch latest quote snapshots for multiple tickers."""
    if not tickers:
        raise ValueError("No tickers provided.")

    normalized = normalize_tickers(tickers)
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    for ticker in normalized:
        try:
            results.append(get_live_price(ticker))
        except Exception as exc:
            errors.append(f"{ticker}: {exc}")

    if not results:
        raise ValueError("; ".join(errors) if errors else "No live prices available.")

    return results

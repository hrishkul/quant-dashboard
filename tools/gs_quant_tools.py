"""
GS Quant tools — optional gs-quant powered analytics.

These tools are designed to work in two modes:
1) Open-data mode: uses yfinance/FRED data with gs_quant timeseries functions.
2) Session-backed mode: optionally initializes GsSession for licensed datasets.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from config import settings
from data.fetcher import get_portfolio_data, get_fred_series
from data.ticker_utils import normalize_tickers
from tools import ToolDefinition, ToolResult


def _get_ts_functions() -> dict[str, Any]:
    """
    Lazy import gs_quant timeseries functions.

    Raises RuntimeError with install guidance when unavailable.
    """
    try:
        from gs_quant.timeseries.econometrics import (
            returns as gs_returns,
            volatility as gs_volatility,
            max_drawdown as gs_max_drawdown,
            sharpe_ratio as gs_sharpe_ratio,
        )
        from gs_quant.timeseries.technicals import (
            moving_average as gs_moving_average,
            macd as gs_macd,
        )
        from gs_quant.timeseries.statistics import zscores as gs_zscores
    except Exception as e:
        raise RuntimeError(
            "gs_quant is not available. Install it with: pip install gs-quant"
        ) from e

    return {
        "returns": gs_returns,
        "volatility": gs_volatility,
        "max_drawdown": gs_max_drawdown,
        "sharpe_ratio": gs_sharpe_ratio,
        "moving_average": gs_moving_average,
        "macd": gs_macd,
        "zscores": gs_zscores,
    }


def _safe_last(series: pd.Series | None) -> float | None:
    if series is None:
        return None
    if len(series.dropna()) == 0:
        return None
    return float(series.dropna().iloc[-1])


def _maybe_init_gs_session(
    client_id: str | None = None,
    client_secret: str | None = None,
    environment: str | None = None,
) -> dict[str, Any]:
    """
    Initialize GsSession when credentials are provided.

    Returns a status dict; never raises.
    """
    cid = client_id or settings.GS_QUANT_CLIENT_ID
    sec = client_secret or settings.GS_QUANT_CLIENT_SECRET
    env_raw = (environment or settings.GS_QUANT_ENV or "prod").lower()

    if not cid or not sec:
        return {
            "initialized": False,
            "mode": "open_data_only",
            "message": "No GS credentials configured. Using open-data mode.",
        }

    try:
        from gs_quant.session import GsSession, Environment
    except Exception as e:
        return {
            "initialized": False,
            "mode": "open_data_only",
            "message": f"gs_quant session import failed: {e}",
        }

    env_map = {
        "prod": Environment.PROD,
        "production": Environment.PROD,
        "qa": Environment.QA,
    }
    env = env_map.get(env_raw, Environment.PROD)

    try:
        GsSession.use(environment_or_domain=env, client_id=cid, client_secret=sec)
        return {
            "initialized": True,
            "mode": "session_backed",
            "environment": str(env),
            "message": "GsSession initialized successfully.",
        }
    except Exception as e:
        return {
            "initialized": False,
            "mode": "open_data_only",
            "message": f"GsSession init failed: {e}",
        }


def _handle_gsq_session_status(params: dict) -> ToolResult:
    """Initialize/check gs-quant session status."""
    status = _maybe_init_gs_session(
        client_id=params.get("client_id"),
        client_secret=params.get("client_secret"),
        environment=params.get("environment"),
    )
    return ToolResult(success=True, data=status)


def _handle_gsq_timeseries_analytics(params: dict) -> ToolResult:
    """
    Analyze one or more tickers using gs_quant timeseries functions.
    """
    tickers = normalize_tickers(params.get("tickers") or [])
    start = params.get("start", "2020-01-01")
    end = params.get("end")
    window = int(params.get("window", 22))
    include_series = bool(params.get("include_series", False))

    if not tickers:
        return ToolResult(success=False, error="'tickers' is required.")
    if window < 2:
        return ToolResult(success=False, error="'window' must be >= 2.")

    try:
        ts = _get_ts_functions()
    except RuntimeError as e:
        return ToolResult(success=False, error=str(e))

    prices = get_portfolio_data(tickers, start=start, end=end)
    result_rows: list[dict[str, Any]] = []
    series_payload: dict[str, Any] = {}

    for ticker in prices.columns:
        s = prices[ticker].dropna()
        if len(s) < max(window, 10):
            continue

        ret = ts["returns"](s)
        vol = ts["volatility"](s, window)
        mdd = ts["max_drawdown"](s, window)
        ma_fast = ts["moving_average"](s, min(20, window))
        ma_slow = ts["moving_average"](s, max(60, window))
        macd = ts["macd"](s)

        sharpe_val = None
        try:
            # sharpe_ratio may require additional risk-free context in some environments.
            sharpe_val = _safe_last(ts["sharpe_ratio"](s, w=window))
        except Exception:
            sharpe_val = None

        row = {
            "ticker": ticker,
            "last_price": round(float(s.iloc[-1]), 6),
            "period_return": round(float(s.iloc[-1] / s.iloc[0] - 1), 6),
            "volatility_annualized_pct": round(float(_safe_last(vol) or 0.0), 6),
            "max_drawdown_ratio": round(float(_safe_last(mdd) or 0.0), 6),
            "sharpe_ratio": round(float(sharpe_val), 6) if sharpe_val is not None else None,
            "ma_fast": round(float(_safe_last(ma_fast) or 0.0), 6),
            "ma_slow": round(float(_safe_last(ma_slow) or 0.0), 6),
            "macd": round(float(_safe_last(macd) or 0.0), 6),
        }
        result_rows.append(row)

        if include_series:
            series_payload[ticker] = {
                "dates": [str(d.date()) for d in s.index],
                "prices": [float(x) for x in s.values],
                "returns": [float(x) for x in ret.dropna().values],
                "ma_fast": [float(x) for x in ma_fast.dropna().values],
                "ma_slow": [float(x) for x in ma_slow.dropna().values],
                "macd": [float(x) for x in macd.dropna().values],
            }

    if not result_rows:
        return ToolResult(success=False, error="No valid timeseries data found for the requested tickers.")

    data: dict[str, Any] = {
        "library": "gs_quant",
        "window": window,
        "start": str(start),
        "end": str(end) if end else "present",
        "results": result_rows,
    }
    if include_series:
        data["series"] = series_payload
    return ToolResult(success=True, data=data)


def _handle_gsq_portfolio_analytics(params: dict) -> ToolResult:
    """
    Portfolio analytics using gs_quant timeseries functions.
    """
    tickers = normalize_tickers(params.get("tickers") or [])
    weights = params.get("weights")
    start = params.get("start", "2020-01-01")
    end = params.get("end")
    window = int(params.get("window", 22))
    include_series = bool(params.get("include_series", True))

    if not tickers or not weights:
        return ToolResult(success=False, error="'tickers' and 'weights' are required.")
    if len(tickers) != len(weights):
        return ToolResult(success=False, error="tickers and weights must be same length.")
    if window < 2:
        return ToolResult(success=False, error="'window' must be >= 2.")

    try:
        ts = _get_ts_functions()
    except RuntimeError as e:
        return ToolResult(success=False, error=str(e))

    prices = get_portfolio_data(tickers, start=start, end=end)

    pairs = [(t, float(w)) for t, w in zip(tickers, weights) if t in prices.columns]
    if len(pairs) < 2:
        return ToolResult(success=False, error=f"Only {len(pairs)} ticker(s) have price data. Need at least 2.")

    used_tickers, used_weights = zip(*pairs)
    w = np.array(used_weights, dtype=float)
    if np.isclose(w.sum(), 0):
        return ToolResult(success=False, error="Weights sum to zero.")
    w = w / w.sum()

    px = prices[list(used_tickers)].dropna()
    norm = px / px.iloc[0]
    port_index = (norm.values @ w)
    port_series = pd.Series(port_index, index=norm.index, name="portfolio_index")

    ret = ts["returns"](port_series)
    vol = ts["volatility"](port_series, window)
    mdd = ts["max_drawdown"](port_series, window)

    sharpe_val = None
    try:
        sharpe_val = _safe_last(ts["sharpe_ratio"](port_series, w=window))
    except Exception:
        sharpe_val = None

    arr = ret.dropna().values
    var95 = float(np.percentile(arr, 5)) if len(arr) > 0 else 0.0
    cvar95 = float(arr[arr <= var95].mean()) if len(arr) > 0 and np.any(arr <= var95) else var95

    data: dict[str, Any] = {
        "library": "gs_quant",
        "tickers_used": list(used_tickers),
        "weights_used": [round(float(x), 6) for x in w],
        "window": window,
        "metrics": {
            "total_return": round(float(port_series.iloc[-1] - 1), 6),
            "volatility_annualized_pct": round(float(_safe_last(vol) or 0.0), 6),
            "max_drawdown_ratio": round(float(_safe_last(mdd) or 0.0), 6),
            "sharpe_ratio": round(float(sharpe_val), 6) if sharpe_val is not None else None,
            "var_95": round(var95, 6),
            "cvar_95": round(cvar95, 6),
        },
        "period": {"start": str(start), "end": str(end) if end else "present"},
    }
    if include_series:
        data["series"] = {
            "dates": [str(d.date()) for d in port_series.index],
            "portfolio_index": [float(x) for x in port_series.values],
            "portfolio_returns": [float(x) for x in ret.dropna().values],
        }
    return ToolResult(success=True, data=data)


def _handle_gsq_macro_overlay(params: dict) -> ToolResult:
    """
    Macro overlay using open FRED series + gs_quant z-score analytics.
    """
    series_ids = params.get("series_ids") or ["DGS10", "DGS2", "VIXCLS"]
    start = params.get("start", "2018-01-01")
    end = params.get("end")
    window = int(params.get("window", 60))

    if not isinstance(series_ids, list) or not series_ids:
        return ToolResult(success=False, error="'series_ids' must be a non-empty list.")
    if window < 5:
        return ToolResult(success=False, error="'window' must be >= 5.")

    try:
        ts = _get_ts_functions()
    except RuntimeError as e:
        return ToolResult(success=False, error=str(e))

    results = []
    for sid in series_ids:
        try:
            s = get_fred_series(sid, start=start, end=end).dropna()
            if len(s) < window:
                continue
            z = ts["zscores"](s, window)
            results.append({
                "series_id": sid,
                "latest_value": round(float(s.iloc[-1]), 6),
                "zscore": round(float(_safe_last(z) or 0.0), 6),
                "start_date": str(s.index[0].date()),
                "end_date": str(s.index[-1].date()),
            })
        except Exception as e:
            results.append({
                "series_id": sid,
                "error": str(e),
            })

    if not results:
        return ToolResult(success=False, error="No macro series results produced.")

    return ToolResult(success=True, data={
        "library": "gs_quant",
        "window": window,
        "as_of": datetime.now(timezone.utc).isoformat(),
        "results": results,
    })


GSQ_SESSION_STATUS = ToolDefinition(
    name="gsq_session_status",
    description=(
        "Initialize and report gs-quant session status. "
        "Uses GS_QUANT_CLIENT_ID / GS_QUANT_CLIENT_SECRET when provided."
    ),
    parameters={
        "type": "object",
        "properties": {
            "client_id": {"type": "string"},
            "client_secret": {"type": "string"},
            "environment": {"type": "string", "description": "prod or qa", "default": "prod"},
        },
    },
    handler=_handle_gsq_session_status,
)

GSQ_TIMESERIES_ANALYTICS = ToolDefinition(
    name="gsq_timeseries_analytics",
    description=(
        "Run gs-quant timeseries analytics (returns, volatility, drawdown, moving averages, MACD) "
        "on open-market price data for one or more tickers."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "start": {"type": "string", "default": "2020-01-01"},
            "end": {"type": "string"},
            "window": {"type": "integer", "default": 22},
            "include_series": {"type": "boolean", "default": False},
        },
        "required": ["tickers"],
    },
    handler=_handle_gsq_timeseries_analytics,
)

GSQ_PORTFOLIO_ANALYTICS = ToolDefinition(
    name="gsq_portfolio_analytics",
    description=(
        "Run gs-quant driven portfolio analytics from tickers + weights on open-market price data. "
        "Returns total return, volatility, drawdown, Sharpe (when available), VaR and CVaR."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "weights": {"type": "array", "items": {"type": "number"}},
            "start": {"type": "string", "default": "2020-01-01"},
            "end": {"type": "string"},
            "window": {"type": "integer", "default": 22},
            "include_series": {"type": "boolean", "default": True},
        },
        "required": ["tickers", "weights"],
    },
    handler=_handle_gsq_portfolio_analytics,
)

GSQ_MACRO_OVERLAY = ToolDefinition(
    name="gsq_macro_overlay",
    description=(
        "Compute gs-quant z-score overlays for macro series sourced from FRED. "
        "Useful for macro regime context and portfolio commentary."
    ),
    parameters={
        "type": "object",
        "properties": {
            "series_ids": {"type": "array", "items": {"type": "string"}},
            "start": {"type": "string", "default": "2018-01-01"},
            "end": {"type": "string"},
            "window": {"type": "integer", "default": 60},
        },
    },
    handler=_handle_gsq_macro_overlay,
)

ALL_TOOLS = [
    GSQ_SESSION_STATUS,
    GSQ_TIMESERIES_ANALYTICS,
    GSQ_PORTFOLIO_ANALYTICS,
    GSQ_MACRO_OVERLAY,
]

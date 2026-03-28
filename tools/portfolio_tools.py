"""
Portfolio tools — JSON-in / JSON-out wrappers for portfolio operations.
"""

from __future__ import annotations

import numpy as np

from data.fetcher import get_portfolio_data
from data.ticker_utils import normalize_tickers
from data.validator import compute_returns, validate_returns
from quant_engine.portfolio import (
    Portfolio,
    portfolio_return,
    cumulative_return,
)
from quant_engine.risk import (
    annualized_volatility,
    sharpe_ratio,
    max_drawdown,
    value_at_risk,
)
from tools import ToolDefinition, ToolResult


def _handle_calculate_portfolio_metrics(params: dict) -> ToolResult:
    """Calculate comprehensive portfolio metrics."""
    tickers = normalize_tickers(params.get("tickers") or [])
    weights = params.get("weights")
    start = params.get("start", "2020-01-01")
    end = params.get("end")

    if not tickers or not weights:
        return ToolResult(success=False, error="'tickers' and 'weights' are required.")
    if len(tickers) != len(weights):
        return ToolResult(success=False, error="tickers and weights must be same length.")

    w = np.array(weights, dtype=float)
    if not np.isclose(w.sum(), 1.0, atol=1e-4):
        return ToolResult(success=False, error=f"Weights must sum to 1.0, got {w.sum():.4f}")

    prices = get_portfolio_data(tickers, start, end)
    returns = compute_returns(prices)
    validate_returns(returns)

    pr = portfolio_return(w, returns)
    cum = cumulative_return(pr)

    data = {
        "tickers": tickers,
        "weights": weights,
        "annualized_volatility": round(float(annualized_volatility(returns, w)), 6),
        "sharpe_ratio": round(float(sharpe_ratio(pr)), 4),
        "max_drawdown": round(float(max_drawdown(cum)), 6),
        "var_95": round(float(value_at_risk(pr, 0.95)), 6),
        "total_return": round(float(cum.iloc[-1] - 1), 6),
        "n_days": len(returns),
        "start_date": str(returns.index[0].date()),
        "end_date": str(returns.index[-1].date()),
    }
    return ToolResult(success=True, data=data)


def _handle_get_portfolio_returns(params: dict) -> ToolResult:
    """Get daily portfolio return series."""
    tickers = normalize_tickers(params.get("tickers") or [])
    weights = params.get("weights")
    start = params.get("start", "2020-01-01")
    end = params.get("end")

    if not tickers or not weights:
        return ToolResult(success=False, error="'tickers' and 'weights' are required.")

    w = np.array(weights, dtype=float)
    prices = get_portfolio_data(tickers, start, end)
    returns = compute_returns(prices)
    pr = portfolio_return(w, returns)
    cum = cumulative_return(pr)

    data = {
        "dates": [str(d.date()) for d in pr.index],
        "daily_returns": [round(float(r), 6) for r in pr.values],
        "cumulative_returns": [round(float(c), 6) for c in cum.values],
    }
    return ToolResult(success=True, data=data)


# ── Tool Definitions ────────────────────────────────────────────

CALCULATE_PORTFOLIO_METRICS = ToolDefinition(
    name="calculate_portfolio_metrics",
    description="Calculate comprehensive portfolio metrics including Sharpe, volatility, VaR, max drawdown, and total return.",
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}, "description": "List of ticker symbols"},
            "weights": {"type": "array", "items": {"type": "number"}, "description": "Portfolio weights (must sum to 1)"},
            "start": {"type": "string", "description": "Start date (YYYY-MM-DD)", "default": "2020-01-01"},
            "end": {"type": "string", "description": "End date (YYYY-MM-DD, default today)"},
        },
        "required": ["tickers", "weights"],
    },
    handler=_handle_calculate_portfolio_metrics,
)

GET_PORTFOLIO_RETURNS = ToolDefinition(
    name="get_portfolio_returns",
    description="Get the daily and cumulative return series for a portfolio.",
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "weights": {"type": "array", "items": {"type": "number"}},
            "start": {"type": "string", "default": "2020-01-01"},
            "end": {"type": "string"},
        },
        "required": ["tickers", "weights"],
    },
    handler=_handle_get_portfolio_returns,
)

ALL_TOOLS = [CALCULATE_PORTFOLIO_METRICS, GET_PORTFOLIO_RETURNS]

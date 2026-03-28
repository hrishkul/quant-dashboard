"""
Optimization tools — JSON-in / JSON-out wrappers for portfolio optimization.
"""

from __future__ import annotations

import numpy as np

from data.fetcher import get_portfolio_data
from data.ticker_utils import normalize_tickers
from data.validator import compute_returns, validate_returns
from quant_engine.optimization import (
    mean_variance_optimize,
    max_sharpe,
    min_variance,
    risk_parity,
    efficient_frontier,
)
from quant_engine.portfolio import portfolio_return
from quant_engine.risk import annualized_volatility, sharpe_ratio
from tools import ToolDefinition, ToolResult


def _handle_optimize_portfolio(params: dict) -> ToolResult:
    """Run portfolio optimization."""
    tickers = normalize_tickers(params.get("tickers") or [])
    method = params.get("method", "max_sharpe")
    start = params.get("start", "2020-01-01")
    end = params.get("end")
    target_return = params.get("target_return")
    risk_free_rate = params.get("risk_free_rate", 0.0)
    max_volatility = params.get("max_volatility")

    if not tickers:
        return ToolResult(success=False, error="'tickers' is required.")

    valid_methods = ["max_sharpe", "min_variance", "risk_parity", "mean_variance"]
    if method not in valid_methods:
        return ToolResult(success=False, error=f"Invalid method '{method}'. Choose from: {valid_methods}")

    prices = get_portfolio_data(tickers, start, end)
    returns = compute_returns(prices)
    validate_returns(returns)

    # Run optimization
    if method == "max_sharpe":
        w = max_sharpe(returns, risk_free_rate=risk_free_rate)
    elif method == "min_variance":
        w = min_variance(returns)
    elif method == "risk_parity":
        w = risk_parity(returns)
    elif method == "mean_variance":
        if target_return is None:
            return ToolResult(success=False, error="'target_return' is required for mean_variance method.")
        w = mean_variance_optimize(returns, target_return)

    # Check volatility constraint if specified
    vol = annualized_volatility(returns, w)
    if max_volatility and vol > max_volatility:
        # Retry with min_variance as fallback
        w_minvar = min_variance(returns)
        vol_minvar = annualized_volatility(returns, w_minvar)
        if vol_minvar <= max_volatility:
            w = w_minvar
            vol = vol_minvar
            method = "min_variance (fallback due to volatility constraint)"
        else:
            return ToolResult(
                success=False,
                error=f"Cannot achieve volatility ≤ {max_volatility:.2%}. Minimum achievable: {vol_minvar:.2%}",
            )

    pr = portfolio_return(w, returns)

    # Compare with equal-weight
    eq_w = np.ones(len(tickers)) / len(tickers)
    eq_pr = portfolio_return(eq_w, returns)

    data = {
        "method": method,
        "tickers": tickers,
        "optimal_weights": {t: round(float(wi), 6) for t, wi in zip(tickers, w)},
        "optimal_sharpe": round(float(sharpe_ratio(pr)), 4),
        "optimal_volatility": round(float(vol), 6),
        "equal_weight_sharpe": round(float(sharpe_ratio(eq_pr)), 4),
        "equal_weight_volatility": round(float(annualized_volatility(returns, eq_w)), 6),
        "improvement": round(float(sharpe_ratio(pr) - sharpe_ratio(eq_pr)), 4),
    }
    return ToolResult(success=True, data=data)


def _handle_get_efficient_frontier(params: dict) -> ToolResult:
    """Trace the efficient frontier."""
    tickers = normalize_tickers(params.get("tickers") or [])
    n_points = params.get("n_points", 30)
    start = params.get("start", "2020-01-01")
    end = params.get("end")

    if not tickers:
        return ToolResult(success=False, error="'tickers' is required.")

    prices = get_portfolio_data(tickers, start, end)
    returns = compute_returns(prices)
    ef = efficient_frontier(returns, n_points=n_points)

    data = {
        "tickers": tickers,
        "frontier_points": ef.to_dict(orient="records"),
        "n_points": len(ef),
    }
    return ToolResult(success=True, data=data)


# ── Tool Definitions ────────────────────────────────────────────

OPTIMIZE_PORTFOLIO = ToolDefinition(
    name="optimize_portfolio",
    description="Optimize portfolio weights using max Sharpe, min variance, risk parity, or mean-variance optimization. Optionally constrain max volatility.",
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "method": {"type": "string", "enum": ["max_sharpe", "min_variance", "risk_parity", "mean_variance"], "default": "max_sharpe"},
            "target_return": {"type": "number", "description": "Required for mean_variance method"},
            "risk_free_rate": {"type": "number", "default": 0.0},
            "max_volatility": {"type": "number", "description": "Max annualized volatility constraint"},
            "start": {"type": "string", "default": "2020-01-01"},
            "end": {"type": "string"},
        },
        "required": ["tickers"],
    },
    handler=_handle_optimize_portfolio,
)

GET_EFFICIENT_FRONTIER = ToolDefinition(
    name="get_efficient_frontier",
    description="Trace the mean-variance efficient frontier for a set of assets.",
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "n_points": {"type": "integer", "default": 30},
            "start": {"type": "string", "default": "2020-01-01"},
            "end": {"type": "string"},
        },
        "required": ["tickers"],
    },
    handler=_handle_get_efficient_frontier,
)

ALL_TOOLS = [OPTIMIZE_PORTFOLIO, GET_EFFICIENT_FRONTIER]

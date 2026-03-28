"""
Risk tools — JSON-in / JSON-out wrappers for risk analytics.
"""

from __future__ import annotations

import numpy as np

from data.fetcher import get_portfolio_data, get_price_data
from data.ticker_utils import normalize_tickers, normalize_ticker
from data.validator import compute_returns, validate_returns
from quant_engine.portfolio import portfolio_return, cumulative_return
from quant_engine.risk import (
    annualized_volatility,
    beta,
    correlation_matrix,
    max_drawdown,
    value_at_risk,
    expected_shortfall,
    concentration_index,
    sharpe_ratio,
)
from tools import ToolDefinition, ToolResult


def _align_and_normalize_weights(
    tickers: list[str],
    weights: list[float],
    available_tickers: list[str],
) -> tuple[list[str], np.ndarray]:
    """
    Align weights to tickers that have data, then normalize to sum to 1.

    This prevents shape errors and keeps downstream risk metrics stable
    when one or more requested tickers are unavailable.
    """
    if len(tickers) != len(weights):
        raise ValueError("tickers and weights must be same length.")

    pairs = [(t, float(w)) for t, w in zip(tickers, weights) if t in available_tickers]
    if len(pairs) < 2:
        raise ValueError(
            f"Only {len(pairs)} ticker(s) have usable data. Need at least 2."
        )

    aligned_tickers, aligned_weights = zip(*pairs)
    w = np.array(aligned_weights, dtype=float)

    if np.any(w < 0):
        raise ValueError("Negative weights are not allowed.")
    total = float(w.sum())
    if total <= 0:
        raise ValueError("Weights must sum to a positive value.")

    return list(aligned_tickers), w / total


def _handle_compute_var(params: dict) -> ToolResult:
    """Compute Value-at-Risk and Expected Shortfall."""
    tickers = normalize_tickers(params.get("tickers") or [])
    weights = params.get("weights")
    confidence = params.get("confidence", 0.95)
    start = params.get("start", "2020-01-01")
    end = params.get("end")

    if not tickers or not weights:
        return ToolResult(success=False, error="'tickers' and 'weights' are required.")

    prices = get_portfolio_data(tickers, start, end)
    try:
        used_tickers, w = _align_and_normalize_weights(
            tickers=tickers,
            weights=weights,
            available_tickers=list(prices.columns),
        )
    except ValueError as e:
        return ToolResult(success=False, error=str(e))

    returns = compute_returns(prices)
    pr = portfolio_return(w, returns[used_tickers])

    data = {
        "tickers_used": used_tickers,
        "weights_used": [round(float(x), 6) for x in w],
        "confidence": confidence,
        "value_at_risk": round(float(value_at_risk(pr, confidence)), 6),
        "expected_shortfall": round(float(expected_shortfall(pr, confidence)), 6),
        "n_days": len(pr),
    }
    return ToolResult(success=True, data=data)


def _handle_get_correlation_matrix(params: dict) -> ToolResult:
    """Compute correlation matrix."""
    tickers = normalize_tickers(params.get("tickers") or [])
    start = params.get("start", "2020-01-01")
    end = params.get("end")

    if not tickers:
        return ToolResult(success=False, error="'tickers' is required.")

    prices = get_portfolio_data(tickers, start, end)
    returns = compute_returns(prices)
    corr = correlation_matrix(returns)

    data = {
        "tickers": tickers,
        "correlation_matrix": corr.values.round(4).tolist(),
    }
    return ToolResult(success=True, data=data)


def _handle_get_factor_exposure(params: dict) -> ToolResult:
    """Compute portfolio beta vs a benchmark."""
    tickers = normalize_tickers(params.get("tickers") or [])
    weights = params.get("weights")
    benchmark = normalize_ticker(params.get("benchmark", "SPY"))
    start = params.get("start", "2020-01-01")
    end = params.get("end")

    if not tickers or not weights:
        return ToolResult(success=False, error="'tickers' and 'weights' are required.")

    # Get portfolio data
    prices = get_portfolio_data(tickers, start, end)
    try:
        used_tickers, w = _align_and_normalize_weights(
            tickers=tickers,
            weights=weights,
            available_tickers=list(prices.columns),
        )
    except ValueError as e:
        return ToolResult(success=False, error=str(e))

    returns = compute_returns(prices)
    pr = portfolio_return(w, returns[used_tickers])

    # Get benchmark
    bench_prices = get_price_data(benchmark, start, end)
    bench_returns = compute_returns(bench_prices).iloc[:, 0]

    port_beta = beta(pr, bench_returns)

    # Per-asset betas
    asset_betas = {}
    for t in used_tickers:
        asset_betas[t] = round(float(beta(returns[t], bench_returns)), 4)

    data = {
        "benchmark": benchmark,
        "tickers_used": used_tickers,
        "weights_used": [round(float(x), 6) for x in w],
        "portfolio_beta": round(float(port_beta), 4),
        "asset_betas": asset_betas,
        "concentration_index": round(float(concentration_index(w)), 4),
    }
    return ToolResult(success=True, data=data)


# ── Tool Definitions ────────────────────────────────────────────

COMPUTE_VAR = ToolDefinition(
    name="compute_var",
    description="Compute Value-at-Risk (VaR) and Expected Shortfall (CVaR) for a portfolio at a given confidence level.",
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "weights": {"type": "array", "items": {"type": "number"}},
            "confidence": {"type": "number", "default": 0.95, "description": "Confidence level (e.g. 0.95 or 0.99)"},
            "start": {"type": "string", "default": "2020-01-01"},
            "end": {"type": "string"},
        },
        "required": ["tickers", "weights"],
    },
    handler=_handle_compute_var,
)

GET_CORRELATION_MATRIX = ToolDefinition(
    name="get_correlation_matrix",
    description="Compute the pairwise correlation matrix for a set of assets.",
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "start": {"type": "string", "default": "2020-01-01"},
            "end": {"type": "string"},
        },
        "required": ["tickers"],
    },
    handler=_handle_get_correlation_matrix,
)

GET_FACTOR_EXPOSURE = ToolDefinition(
    name="get_factor_exposure",
    description="Compute portfolio and per-asset beta vs a benchmark (default SPY), plus concentration index (HHI).",
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "weights": {"type": "array", "items": {"type": "number"}},
            "benchmark": {"type": "string", "default": "SPY"},
            "start": {"type": "string", "default": "2020-01-01"},
            "end": {"type": "string"},
        },
        "required": ["tickers", "weights"],
    },
    handler=_handle_get_factor_exposure,
)

ALL_TOOLS = [COMPUTE_VAR, GET_CORRELATION_MATRIX, GET_FACTOR_EXPOSURE]

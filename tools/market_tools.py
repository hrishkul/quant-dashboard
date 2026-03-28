"""
Market tools — live prices, ESG snapshots, and plotting utilities.

All tools follow the JSON-in / JSON-out deterministic wrapper pattern.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder

from data.fetcher import (
    get_live_prices as _get_live_prices,
    get_esg_data_bulk,
    get_portfolio_data,
    get_price_data,
)
from data.ticker_utils import normalize_tickers, normalize_ticker
from tools import ToolDefinition, ToolResult


def _serialize_figure(fig: go.Figure) -> dict:
    """Convert a Plotly figure into a JSON-serializable dict."""
    return json.loads(json.dumps(fig, cls=PlotlyJSONEncoder))


def _downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    """Downsample a DataFrame to keep payload sizes manageable."""
    if len(df) <= max_points:
        return df

    step = max(1, len(df) // max_points)
    sampled = df.iloc[::step]
    if sampled.index[-1] != df.index[-1]:
        sampled = pd.concat([sampled, df.iloc[[-1]]])
        sampled = sampled[~sampled.index.duplicated(keep="last")]
    return sampled


def _handle_get_live_prices(params: dict) -> ToolResult:
    """Fetch live market snapshots for one or more tickers."""
    tickers = normalize_tickers(params.get("tickers") or [])
    if not tickers:
        return ToolResult(success=False, error="'tickers' is required.")

    try:
        quotes = _get_live_prices(tickers)
    except ValueError as exc:
        return ToolResult(success=False, error=str(exc))

    return ToolResult(success=True, data={
        "tickers_requested": tickers,
        "quotes": quotes,
        "count": len(quotes),
    })


def _handle_get_esg_data(params: dict) -> ToolResult:
    """Fetch ESG snapshot data for one or more tickers."""
    tickers = normalize_tickers(params.get("tickers") or [])
    if not tickers:
        return ToolResult(success=False, error="'tickers' is required.")

    try:
        snapshots = get_esg_data_bulk(tickers)
    except ValueError as exc:
        return ToolResult(success=False, error=str(exc))

    return ToolResult(success=True, data={
        "tickers_requested": tickers,
        "esg_snapshots": snapshots,
        "count": len(snapshots),
    })


def _handle_plot_price_history(params: dict) -> ToolResult:
    """Build a multi-line price history chart."""
    tickers = normalize_tickers(params.get("tickers") or [])
    start = params.get("start", "2020-01-01")
    end = params.get("end")
    normalize = bool(params.get("normalize", True))
    max_points = int(params.get("max_points", 750))

    if not tickers:
        return ToolResult(success=False, error="'tickers' is required.")
    if max_points < 50:
        return ToolResult(success=False, error="'max_points' must be >= 50.")

    try:
        prices = get_portfolio_data(tickers, start=start, end=end)
    except ValueError as exc:
        return ToolResult(success=False, error=str(exc))

    chart_df = prices.copy()
    y_label = "Price (USD)"
    if normalize:
        chart_df = (chart_df / chart_df.iloc[0]) * 100.0
        y_label = "Indexed Price (Start=100)"

    chart_df = _downsample(chart_df, max_points=max_points)
    fig = go.Figure()
    for ticker in chart_df.columns:
        fig.add_trace(go.Scatter(
            x=chart_df.index,
            y=chart_df[ticker],
            mode="lines",
            name=ticker,
        ))

    fig.update_layout(
        title="Price History",
        xaxis_title="Date",
        yaxis_title=y_label,
        template="plotly_white",
        hovermode="x unified",
    )

    latest_values = {
        t: round(float(chart_df[t].iloc[-1]), 4) for t in chart_df.columns
    }

    return ToolResult(success=True, data={
        "tickers": tickers,
        "period": {"start": str(start), "end": str(end) if end else "present"},
        "normalized": normalize,
        "points": len(chart_df),
        "latest_values": latest_values,
        "figure": _serialize_figure(fig),
    })


def _handle_plot_portfolio_performance(params: dict) -> ToolResult:
    """Build a portfolio cumulative-performance chart."""
    tickers = normalize_tickers(params.get("tickers") or [])
    weights = params.get("weights")
    start = params.get("start", "2020-01-01")
    end = params.get("end")
    benchmark = params.get("benchmark")
    max_points = int(params.get("max_points", 750))

    if not tickers or not weights:
        return ToolResult(success=False, error="'tickers' and 'weights' are required.")
    if len(tickers) != len(weights):
        return ToolResult(success=False, error="tickers and weights must be same length.")
    if max_points < 50:
        return ToolResult(success=False, error="'max_points' must be >= 50.")

    w = np.array(weights, dtype=float)
    if np.isclose(w.sum(), 0.0):
        return ToolResult(success=False, error="Weights cannot all be zero.")
    w = w / w.sum()

    try:
        prices = get_portfolio_data(tickers, start=start, end=end)
    except ValueError as exc:
        return ToolResult(success=False, error=str(exc))

    available = list(prices.columns)
    pairs = [(t, wi) for t, wi in zip(tickers, w) if t in available]
    if len(pairs) < 2:
        return ToolResult(
            success=False,
            error=f"Only {len(pairs)} ticker(s) have price data. Need at least 2.",
        )

    valid_tickers, valid_weights = zip(*pairs)
    valid_weights_arr = np.array(valid_weights, dtype=float)
    valid_weights_arr = valid_weights_arr / valid_weights_arr.sum()

    px = prices[list(valid_tickers)].dropna()
    norm = px / px.iloc[0]
    port_index = norm.values @ valid_weights_arr
    port_series = pd.Series(port_index, index=norm.index, name="Portfolio")
    chart_df = pd.DataFrame({"Portfolio": port_series})

    benchmark_used = None
    if benchmark:
        bench_ticker = normalize_ticker(str(benchmark))
        try:
            bench_prices = get_price_data(bench_ticker, start=start, end=end).iloc[:, 0].dropna()
            if len(bench_prices) > 1:
                bench_index = bench_prices / bench_prices.iloc[0]
                aligned = pd.concat([port_series, bench_index.rename(bench_ticker)], axis=1, join="inner").dropna()
                if not aligned.empty:
                    chart_df = aligned
                benchmark_used = bench_ticker
        except Exception:
            benchmark_used = None

    chart_df = _downsample(chart_df, max_points=max_points)
    fig = go.Figure()
    for col in chart_df.columns:
        fig.add_trace(go.Scatter(
            x=chart_df.index,
            y=chart_df[col],
            mode="lines",
            name=col,
        ))

    fig.update_layout(
        title="Portfolio Cumulative Performance",
        xaxis_title="Date",
        yaxis_title="Growth of $1",
        template="plotly_white",
        hovermode="x unified",
    )

    port_returns = port_series.pct_change().dropna()
    total_return = float(port_series.iloc[-1] - 1)
    ann_return = float((1 + total_return) ** (252 / len(port_returns)) - 1) if len(port_returns) > 0 else 0.0
    ann_vol = float(np.std(port_returns.values) * np.sqrt(252)) if len(port_returns) > 0 else 0.0
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0

    return ToolResult(success=True, data={
        "tickers": list(valid_tickers),
        "weights": [round(float(v), 6) for v in valid_weights_arr],
        "period": {"start": str(start), "end": str(end) if end else "present"},
        "benchmark": benchmark_used,
        "metrics": {
            "total_return": round(total_return, 6),
            "annualized_return": round(ann_return, 6),
            "annualized_volatility": round(ann_vol, 6),
            "sharpe_ratio": round(float(sharpe), 4),
        },
        "points": len(chart_df),
        "figure": _serialize_figure(fig),
    })


GET_LIVE_PRICES = ToolDefinition(
    name="get_live_prices",
    description=(
        "Fetch live quote snapshots (last price, daily change, and market state) "
        "for one or more tickers."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tickers": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ticker symbols, e.g. ['AAPL', 'MSFT']",
            },
        },
        "required": ["tickers"],
    },
    handler=_handle_get_live_prices,
)

GET_ESG_DATA = ToolDefinition(
    name="get_esg_data",
    description=(
        "Fetch ESG snapshots (environment, social, governance, and total ESG scores) "
        "for one or more tickers."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tickers": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ticker symbols to query for ESG metrics.",
            },
        },
        "required": ["tickers"],
    },
    handler=_handle_get_esg_data,
)

PLOT_PRICE_HISTORY = ToolDefinition(
    name="plot_price_history",
    description=(
        "Generate a Plotly line chart for historical price performance of multiple tickers. "
        "Can optionally normalize to an index that starts at 100."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "start": {"type": "string", "description": "Start date (YYYY-MM-DD)", "default": "2020-01-01"},
            "end": {"type": "string", "description": "End date (YYYY-MM-DD, default today)"},
            "normalize": {"type": "boolean", "description": "Normalize each series to 100 at start", "default": True},
            "max_points": {"type": "integer", "description": "Maximum points per series", "default": 750},
        },
        "required": ["tickers"],
    },
    handler=_handle_plot_price_history,
)

PLOT_PORTFOLIO_PERFORMANCE = ToolDefinition(
    name="plot_portfolio_performance",
    description=(
        "Generate a Plotly chart of cumulative portfolio performance from tickers + weights, "
        "with optional benchmark comparison."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "weights": {"type": "array", "items": {"type": "number"}},
            "start": {"type": "string", "description": "Start date (YYYY-MM-DD)", "default": "2020-01-01"},
            "end": {"type": "string", "description": "End date (YYYY-MM-DD, default today)"},
            "benchmark": {"type": "string", "description": "Optional benchmark ticker, e.g. SPY"},
            "max_points": {"type": "integer", "description": "Maximum plotted points", "default": 750},
        },
        "required": ["tickers", "weights"],
    },
    handler=_handle_plot_portfolio_performance,
)

ALL_TOOLS = [
    GET_LIVE_PRICES,
    GET_ESG_DATA,
    PLOT_PRICE_HISTORY,
    PLOT_PORTFOLIO_PERFORMANCE,
]

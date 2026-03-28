"""
Analysis tools — advanced hedge fund analysis features.

New tools following the JSON-in / JSON-out pattern:
  1. conviction_tracker — diff current vs. prior quarter holdings
  2. portfolio_overlap  — weighted position overlap between two funds
  3. clone_backtester   — reconstruct a fund's 13F portfolio + compute returns
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from data.portfolio_db import (
    get_fund_holdings,
    get_fund_tickers_and_weights,
    list_funds,
)
from data.fetcher import get_portfolio_data
from data.ticker_utils import normalize_tickers
from data.validator import compute_returns
from tools import ToolDefinition, ToolResult

logger = logging.getLogger(__name__)


# ── Conviction Tracker ──────────────────────────────────────────


def _handle_conviction_tracker(params: dict) -> ToolResult:
    """
    Diff a fund's current vs. prior quarter holdings.

    Since we currently store only the latest filing per fund, this tool
    compares two fund snapshots that exist in the database. If only one
    snapshot is available, it provides a single-quarter analysis with
    concentration metrics.
    """
    fund_name = params.get("fund_name")
    if not fund_name:
        return ToolResult(success=False, error="'fund_name' is required.")

    # Get current holdings
    holdings_result = get_fund_holdings(fund_name)
    if "error" in holdings_result:
        return ToolResult(success=False, error=holdings_result["error"])

    holdings = holdings_result.get("holdings", [])
    if not holdings:
        return ToolResult(success=False, error=f"No holdings found for {fund_name}.")

    compare_fund = params.get("compare_fund")

    if compare_fund:
        # Compare two different funds' conviction patterns
        compare_result = get_fund_holdings(compare_fund)
        if "error" in compare_result:
            return ToolResult(success=False, error=compare_result["error"])

        current_map = {h["ticker"]: h for h in holdings}
        compare_map = {h["ticker"]: h for h in compare_result.get("holdings", [])}

        new_positions = []
        exits = []
        increased = []
        decreased = []

        all_tickers = set(current_map.keys()) | set(compare_map.keys())
        for t in all_tickers:
            in_current = t in current_map
            in_compare = t in compare_map

            if in_current and not in_compare:
                new_positions.append({
                    "ticker": t,
                    "company": current_map[t].get("company_name", ""),
                    "weight": current_map[t].get("weight", 0),
                })
            elif in_compare and not in_current:
                exits.append({
                    "ticker": t,
                    "company": compare_map[t].get("company_name", ""),
                    "weight": compare_map[t].get("weight", 0),
                })
            elif in_current and in_compare:
                w_curr = current_map[t].get("weight", 0)
                w_comp = compare_map[t].get("weight", 0)
                delta = w_curr - w_comp
                if abs(delta) > 0.01:  # >1% weight change
                    entry = {
                        "ticker": t,
                        "company": current_map[t].get("company_name", ""),
                        f"{fund_name}_weight": round(w_curr, 4),
                        f"{compare_fund}_weight": round(w_comp, 4),
                        "delta": round(delta, 4),
                    }
                    if delta > 0:
                        increased.append(entry)
                    else:
                        decreased.append(entry)

        return ToolResult(success=True, data={
            "fund_name": fund_name,
            "compare_fund": compare_fund,
            "new_in_current": sorted(new_positions, key=lambda x: -x["weight"])[:10],
            "exits_from_current": sorted(exits, key=lambda x: -x["weight"])[:10],
            "increased_conviction": sorted(increased, key=lambda x: -x["delta"])[:10],
            "decreased_conviction": sorted(decreased, key=lambda x: x["delta"])[:10],
            "summary": {
                "unique_to_current": len(new_positions),
                "unique_to_compare": len(exits),
                "significant_changes": len(increased) + len(decreased),
            },
        })
    else:
        # Single fund conviction analysis — concentration metrics
        sorted_h = sorted(holdings, key=lambda x: -x.get("weight", 0))
        weights = [h.get("weight", 0) for h in sorted_h]
        hhi = sum(w ** 2 for w in weights)
        top5_weight = sum(weights[:5])
        top10_weight = sum(weights[:10])

        return ToolResult(success=True, data={
            "fund_name": fund_name,
            "num_positions": len(holdings),
            "top_5_positions": [
                {"ticker": h["ticker"], "company": h.get("company_name", ""),
                 "weight": round(h.get("weight", 0), 4)}
                for h in sorted_h[:5]
            ],
            "concentration_metrics": {
                "hhi": round(hhi, 4),
                "top_5_weight": round(top5_weight, 4),
                "top_10_weight": round(top10_weight, 4),
                "median_position_weight": round(float(np.median(weights)), 4),
            },
        })


CONVICTION_TRACKER = ToolDefinition(
    name="conviction_tracker",
    description=(
        "Analyze a hedge fund's conviction levels or compare two funds' positions. "
        "When called with just a fund_name, returns concentration metrics (HHI, top-5 weight). "
        "When called with fund_name + compare_fund, shows new positions, exits, and "
        "significant weight changes (>1%) between the two funds."
    ),
    parameters={
        "type": "object",
        "properties": {
            "fund_name": {"type": "string", "description": "Primary fund to analyze"},
            "compare_fund": {
                "type": "string",
                "description": "Optional second fund to compare against",
            },
        },
        "required": ["fund_name"],
    },
    handler=_handle_conviction_tracker,
)


# ── Portfolio Overlap ───────────────────────────────────────────


def _handle_portfolio_overlap(params: dict) -> ToolResult:
    """Compute weighted position overlap between two funds."""
    fund_a = params.get("fund_a")
    fund_b = params.get("fund_b")

    if not fund_a or not fund_b:
        return ToolResult(success=False, error="Both 'fund_a' and 'fund_b' are required.")

    # Get holdings for both funds
    a_result = get_fund_holdings(fund_a)
    b_result = get_fund_holdings(fund_b)

    if "error" in a_result:
        return ToolResult(success=False, error=f"{fund_a}: {a_result['error']}")
    if "error" in b_result:
        return ToolResult(success=False, error=f"{fund_b}: {b_result['error']}")

    a_holdings = {h["ticker"]: h for h in a_result.get("holdings", [])}
    b_holdings = {h["ticker"]: h for h in b_result.get("holdings", [])}

    a_tickers = set(a_holdings.keys())
    b_tickers = set(b_holdings.keys())

    shared = a_tickers & b_tickers
    only_a = a_tickers - b_tickers
    only_b = b_tickers - a_tickers

    # Jaccard similarity (unweighted)
    jaccard = len(shared) / len(a_tickers | b_tickers) if (a_tickers | b_tickers) else 0

    # Weighted overlap: sum of min(weight_a, weight_b) for shared positions
    weighted_overlap = 0.0
    shared_details = []
    for t in shared:
        w_a = a_holdings[t].get("weight", 0)
        w_b = b_holdings[t].get("weight", 0)
        overlap = min(w_a, w_b)
        weighted_overlap += overlap
        shared_details.append({
            "ticker": t,
            "company": a_holdings[t].get("company_name", ""),
            f"{fund_a}_weight": round(w_a, 4),
            f"{fund_b}_weight": round(w_b, 4),
            "overlap": round(overlap, 4),
        })

    shared_details.sort(key=lambda x: -x["overlap"])

    return ToolResult(success=True, data={
        "fund_a": fund_a,
        "fund_b": fund_b,
        "overlap_metrics": {
            "shared_positions": len(shared),
            "jaccard_similarity": round(jaccard, 4),
            "weighted_overlap": round(weighted_overlap, 4),
            f"only_{fund_a}": len(only_a),
            f"only_{fund_b}": len(only_b),
        },
        "top_shared_positions": shared_details[:15],
        f"top_unique_to_{fund_a}": [
            {"ticker": t, "weight": round(a_holdings[t].get("weight", 0), 4)}
            for t in sorted(only_a, key=lambda x: -a_holdings[x].get("weight", 0))[:10]
        ],
        f"top_unique_to_{fund_b}": [
            {"ticker": t, "weight": round(b_holdings[t].get("weight", 0), 4)}
            for t in sorted(only_b, key=lambda x: -b_holdings[x].get("weight", 0))[:10]
        ],
    })


PORTFOLIO_OVERLAP = ToolDefinition(
    name="portfolio_overlap",
    description=(
        "Compare two hedge funds' portfolios to find shared positions, unique positions, "
        "and overlap metrics. Returns Jaccard similarity (position overlap), weighted overlap "
        "(sum of min-weights for shared positions), and detailed position-level comparison."
    ),
    parameters={
        "type": "object",
        "properties": {
            "fund_a": {"type": "string", "description": "First fund name"},
            "fund_b": {"type": "string", "description": "Second fund name"},
        },
        "required": ["fund_a", "fund_b"],
    },
    handler=_handle_portfolio_overlap,
)


# ── Clone Backtester ────────────────────────────────────────────


def _handle_clone_backtester(params: dict) -> ToolResult:
    """
    Reconstruct a fund's 13F portfolio and compute historical returns.

    Uses the fund's latest filings to get tickers + weights, then
    fetches historical price data and computes portfolio performance.
    """
    fund_name = params.get("fund_name")
    start = params.get("start", "2023-01-01")
    end = params.get("end")
    top_n = params.get("top_n", 20)

    if not fund_name:
        return ToolResult(success=False, error="'fund_name' is required.")

    # Get tickers and weights from DB
    tw_result = get_fund_tickers_and_weights(fund_name)
    if "error" in tw_result:
        return ToolResult(success=False, error=tw_result["error"])

    all_tickers = tw_result["tickers"]
    all_weights = tw_result["weights"]

    # Take top_n positions by weight (they come pre-sorted desc from DB)
    tickers = normalize_tickers(all_tickers[:top_n])
    weights = all_weights[:top_n]

    if not tickers:
        return ToolResult(success=False, error=f"No tickers found for {fund_name}")

    # Re-normalize weights to sum to 1.0 (after top_n filtering)
    total = sum(weights)
    if total > 0:
        weights = [w / total for w in weights]

    # Fetch price data
    try:
        prices = get_portfolio_data(tickers, start=start, end=end)
    except ValueError as e:
        return ToolResult(success=False, error=str(e))

    # Keep only tickers we got price data for
    available = list(prices.columns)
    valid_pairs = [(t, w) for t, w in zip(tickers, weights) if t in available]

    if len(valid_pairs) < 2:
        return ToolResult(
            success=False,
            error=f"Only {len(valid_pairs)} ticker(s) have price data. Need at least 2.",
        )

    valid_tickers, valid_weights = zip(*valid_pairs)
    valid_weights = np.array(valid_weights, dtype=float)
    valid_weights = valid_weights / valid_weights.sum()  # re-normalize

    # Compute returns
    returns = compute_returns(prices[list(valid_tickers)])
    port_returns = returns.values @ valid_weights

    # Performance metrics
    cumulative = np.cumprod(1 + port_returns)
    total_return = float(cumulative[-1] - 1)
    ann_return = float((1 + total_return) ** (252 / len(port_returns)) - 1) if len(port_returns) > 0 else 0
    ann_vol = float(np.std(port_returns) * np.sqrt(252))
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0

    # Max drawdown
    peak = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - peak) / peak
    max_dd = float(drawdowns.min())

    return ToolResult(success=True, data={
        "fund_name": fund_name,
        "period": {"start": start, "end": end or "present"},
        "positions_used": len(valid_tickers),
        "positions_dropped": len(tickers) - len(valid_tickers),
        "performance": {
            "total_return": round(total_return * 100, 2),
            "annualized_return": round(ann_return * 100, 2),
            "annualized_volatility": round(ann_vol * 100, 2),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown": round(max_dd * 100, 2),
        },
        "top_positions": [
            {"ticker": t, "weight": round(float(w), 4)}
            for t, w in zip(valid_tickers[:10], valid_weights[:10])
        ],
        "data_points": len(port_returns),
        "note": (
            "This backtest uses the LATEST 13F filing weights held static over the period. "
            "Actual fund returns differ due to intra-quarter trading and mark-to-market."
        ),
    })


CLONE_BACKTESTER = ToolDefinition(
    name="clone_backtester",
    description=(
        "Backtest a hedge fund's 13F portfolio — reconstruct their latest holdings "
        "and compute historical return, volatility, Sharpe ratio, and max drawdown "
        "over a specified period. Uses the top N positions from their most recent filing."
    ),
    parameters={
        "type": "object",
        "properties": {
            "fund_name": {"type": "string", "description": "Fund name (must be ingested first)"},
            "start": {"type": "string", "description": "Backtest start date (YYYY-MM-DD, default 2023-01-01)"},
            "end": {"type": "string", "description": "Backtest end date (YYYY-MM-DD, default today)"},
            "top_n": {"type": "integer", "description": "Use top N positions by weight (default 20)"},
        },
        "required": ["fund_name"],
    },
    handler=_handle_clone_backtester,
)


ALL_TOOLS = [
    CONVICTION_TRACKER,
    PORTFOLIO_OVERLAP,
    CLONE_BACKTESTER,
]

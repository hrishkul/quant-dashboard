"""
Stress testing tools — JSON-in / JSON-out wrappers for stress tests.
"""

from __future__ import annotations

import numpy as np

from data.fetcher import get_portfolio_data
from data.ticker_utils import normalize_tickers
from data.validator import compute_returns, validate_returns
from quant_engine.stress import (
    historical_replay,
    replay_named_crisis,
    custom_shock,
    monte_carlo_simulation,
    CRISIS_WINDOWS,
)
from tools import ToolDefinition, ToolResult


def _handle_run_stress_test(params: dict) -> ToolResult:
    """Run stress tests — historical replay, custom shock, or Monte Carlo."""
    tickers = normalize_tickers(params.get("tickers") or [])
    weights = params.get("weights")
    test_type = params.get("test_type", "historical")
    start = params.get("start", "2018-01-01")
    end = params.get("end")

    if not tickers or not weights:
        return ToolResult(success=False, error="'tickers' and 'weights' are required.")

    w = np.array(weights, dtype=float)
    prices = get_portfolio_data(tickers, start, end)
    returns = compute_returns(prices)

    if test_type == "historical":
        crisis_name = params.get("crisis_name", "COVID_2020")
        try:
            result = replay_named_crisis(returns, w, crisis_name)
            # Remove daily_returns to keep response compact
            result.pop("daily_returns", None)
            return ToolResult(success=True, data={"test_type": "historical", **result})
        except ValueError as e:
            return ToolResult(success=False, error=str(e))

    elif test_type == "custom_shock":
        shocks = params.get("shocks")
        if not shocks:
            return ToolResult(success=False, error="'shocks' dict is required for custom_shock test.")
        result = custom_shock(returns, w, shocks)
        return ToolResult(success=True, data={"test_type": "custom_shock", **result})

    elif test_type == "monte_carlo":
        n_sims = params.get("n_simulations", 10000)
        n_days = params.get("n_days", 252)
        seed = params.get("seed", 42)
        result = monte_carlo_simulation(returns, w, n_sims, n_days, seed)
        return ToolResult(success=True, data={"test_type": "monte_carlo", **result})

    else:
        return ToolResult(
            success=False,
            error=f"Invalid test_type '{test_type}'. Choose from: historical, custom_shock, monte_carlo",
        )


def _handle_list_crises(params: dict) -> ToolResult:
    """List available predefined crisis windows."""
    data = {
        "available_crises": {
            name: {"start": s, "end": e}
            for name, (s, e) in CRISIS_WINDOWS.items()
        }
    }
    return ToolResult(success=True, data=data)


# ── Tool Definitions ────────────────────────────────────────────

RUN_STRESS_TEST = ToolDefinition(
    name="run_stress_test",
    description="Run a stress test on a portfolio: historical crisis replay, custom shock scenario, or Monte Carlo simulation.",
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}},
            "weights": {"type": "array", "items": {"type": "number"}},
            "test_type": {"type": "string", "enum": ["historical", "custom_shock", "monte_carlo"], "default": "historical"},
            "crisis_name": {"type": "string", "description": "For historical: GFC_2008, COVID_2020, DOT_COM_2000, EURO_DEBT_2011"},
            "shocks": {"type": "object", "description": "For custom_shock: {ticker: shock_magnitude}"},
            "n_simulations": {"type": "integer", "default": 10000},
            "n_days": {"type": "integer", "default": 252},
            "seed": {"type": "integer", "default": 42},
            "start": {"type": "string", "default": "2018-01-01"},
            "end": {"type": "string"},
        },
        "required": ["tickers", "weights"],
    },
    handler=_handle_run_stress_test,
)

LIST_CRISES = ToolDefinition(
    name="list_crises",
    description="List all available predefined crisis windows for historical replay.",
    parameters={"type": "object", "properties": {}},
    handler=_handle_list_crises,
)

ALL_TOOLS = [RUN_STRESS_TEST, LIST_CRISES]

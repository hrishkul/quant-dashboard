"""
Specialized agent nodes for the LangGraph orchestrator.

Each function is a LangGraph node that:
  • Reads from the shared AgentState
  • Invokes deterministic tool(s) via the ToolRegistry
  • Writes its results into state["agent_outputs"]
  • NEVER computes financial values directly
"""

from __future__ import annotations

import logging
from typing import Any

from agents import AgentState
from tools import ToolRegistry

logger = logging.getLogger(__name__)


# ── Helper ──────────────────────────────────────────────────────


def _invoke_tool(
    registry: ToolRegistry,
    tool_name: str,
    params: dict[str, Any],
    reasoning: str = "",
) -> dict[str, Any]:
    """Invoke a tool and return a structured record."""
    logger.info("Tool call: %s — %s", tool_name, reasoning)
    result = registry.invoke(tool_name, params)
    return {
        "tool_name": tool_name,
        "params": params,
        "reasoning": reasoning,
        "success": result.success,
        "data": result.data,
        "error": result.error,
    }


# ── Node factories ──────────────────────────────────────────────
# Each factory returns a node function bound to a specific registry.


def make_portfolio_node(registry: ToolRegistry):
    """Create the portfolio agent node."""

    def portfolio_node(state: AgentState) -> dict:
        params: dict[str, Any] = {
            "tickers": state["tickers"],
            "weights": state["weights"],
        }
        extra = state.get("parameters", {})
        if "start" in extra:
            params["start"] = extra["start"]
        if "end" in extra:
            params["end"] = extra["end"]

        record = _invoke_tool(
            registry,
            "calculate_portfolio_metrics",
            params,
            reasoning="Computing portfolio metrics (return, vol, Sharpe, drawdown).",
        )

        output: dict[str, Any] = {}
        if record["success"]:
            output = {
                "data": record["data"],
                "confidence": 0.95,
                "summary": (
                    f"Portfolio metrics: Sharpe={record['data'].get('sharpe_ratio')}, "
                    f"Vol={record['data'].get('annualized_volatility')}, "
                    f"MaxDD={record['data'].get('max_drawdown')}"
                ),
            }
        else:
            output = {
                "data": {},
                "confidence": 0.0,
                "summary": f"Failed: {record['error']}",
            }

        return {
            "agent_outputs": {**state.get("agent_outputs", {}), "PortfolioAgent": output},
            "tool_calls_log": state.get("tool_calls_log", []) + [record],
        }

    return portfolio_node


def make_risk_node(registry: ToolRegistry):
    """Create the risk agent node."""

    def risk_node(state: AgentState) -> dict:
        query_lower = state.get("user_query", "").lower()
        params: dict[str, Any] = {
            "tickers": state["tickers"],
            "weights": state["weights"],
        }
        extra = state.get("parameters", {})
        if "start" in extra:
            params["start"] = extra["start"]
        if "end" in extra:
            params["end"] = extra["end"]

        records: list[dict] = []
        all_data: dict[str, Any] = {}
        all_succeeded = True

        # VaR / CVaR
        if any(kw in query_lower for kw in ["var", "risk", "shortfall", "cvar"]) or not records:
            confidence = extra.get("confidence", 0.95)
            var_params = {**params, "confidence": confidence}
            rec = _invoke_tool(
                registry,
                "compute_var",
                var_params,
                reasoning=f"Computing VaR/CVaR at {confidence:.0%} confidence.",
            )
            records.append(rec)
            if rec["success"]:
                all_data.update(rec["data"])
            else:
                all_succeeded = False

        # Correlation
        if any(kw in query_lower for kw in ["correlation", "corr", "diversif"]):
            corr_params = {"tickers": state["tickers"]}
            if "start" in extra:
                corr_params["start"] = extra["start"]
            if "end" in extra:
                corr_params["end"] = extra["end"]
            rec = _invoke_tool(
                registry,
                "get_correlation_matrix",
                corr_params,
                reasoning="Computing asset correlation matrix.",
            )
            records.append(rec)
            if rec["success"]:
                all_data.update(rec["data"])
            else:
                all_succeeded = False

        # Factor exposure
        if any(kw in query_lower for kw in ["beta", "factor", "exposure", "benchmark"]):
            benchmark = extra.get("benchmark", "SPY")
            factor_params = {**params, "benchmark": benchmark}
            rec = _invoke_tool(
                registry,
                "get_factor_exposure",
                factor_params,
                reasoning=f"Computing factor exposure vs {benchmark}.",
            )
            records.append(rec)
            if rec["success"]:
                all_data.update(rec["data"])
            else:
                all_succeeded = False

        # Default: VaR if nothing matched
        if not records:
            rec = _invoke_tool(
                registry,
                "compute_var",
                params,
                reasoning="Default risk: computing VaR/CVaR.",
            )
            records.append(rec)
            if rec["success"]:
                all_data.update(rec["data"])
            else:
                all_succeeded = False

        output = {
            "data": all_data,
            "confidence": 0.90 if all_succeeded else 0.3,
            "summary": (
                f"Risk analysis complete: {len(records)} tool(s) executed."
                if all_succeeded
                else "Risk analysis partially failed."
            ),
        }

        return {
            "agent_outputs": {**state.get("agent_outputs", {}), "RiskAgent": output},
            "tool_calls_log": state.get("tool_calls_log", []) + records,
        }

    return risk_node


def make_optimization_node(registry: ToolRegistry):
    """Create the optimization agent node."""

    def optimization_node(state: AgentState) -> dict:
        query_lower = state.get("user_query", "").lower()
        extra = state.get("parameters", {})

        params: dict[str, Any] = {"tickers": state["tickers"]}
        if "start" in extra:
            params["start"] = extra["start"]
        if "end" in extra:
            params["end"] = extra["end"]

        method = extra.get("method", "max_sharpe")
        if "risk parity" in query_lower:
            method = "risk_parity"
        elif "min" in query_lower and "var" in query_lower:
            method = "min_variance"
        elif "target" in query_lower or "mean_variance" in query_lower:
            method = "mean_variance"
        params["method"] = method

        if method == "mean_variance" and "target_return" in extra:
            params["target_return"] = extra["target_return"]
        if "risk_free_rate" in extra:
            params["risk_free_rate"] = extra["risk_free_rate"]
        if "max_volatility" in extra:
            params["max_volatility"] = extra["max_volatility"]

        record = _invoke_tool(
            registry,
            "optimize_portfolio",
            params,
            reasoning=f"Running {method} optimization.",
        )

        if record["success"]:
            output = {
                "data": record["data"],
                "confidence": 0.92,
                "summary": (
                    f"Optimization ({method}) complete. "
                    f"Sharpe: {record['data'].get('optimal_sharpe')}, "
                    f"Improvement: {record['data'].get('improvement')}"
                ),
            }
        else:
            output = {
                "data": {},
                "confidence": 0.0,
                "summary": f"Optimization failed: {record['error']}",
            }

        return {
            "agent_outputs": {**state.get("agent_outputs", {}), "OptimizationAgent": output},
            "tool_calls_log": state.get("tool_calls_log", []) + [record],
        }

    return optimization_node


def make_stress_node(registry: ToolRegistry):
    """Create the stress test agent node."""

    def stress_node(state: AgentState) -> dict:
        query_lower = state.get("user_query", "").lower()
        extra = state.get("parameters", {})

        params: dict[str, Any] = {
            "tickers": state["tickers"],
            "weights": state["weights"],
        }
        if "start" in extra:
            params["start"] = extra["start"]

        # Determine test type
        if "monte carlo" in query_lower:
            params["test_type"] = "monte_carlo"
            params["n_simulations"] = extra.get("n_simulations", 10000)
            params["n_days"] = extra.get("n_days", 252)
        elif "shock" in query_lower or "custom" in query_lower:
            params["test_type"] = "custom_shock"
            params["shocks"] = extra.get("shocks", {})
        else:
            params["test_type"] = "historical"
            params["crisis_name"] = extra.get("crisis_name", "COVID_2020")

        record = _invoke_tool(
            registry,
            "run_stress_test",
            params,
            reasoning=f"Running {params['test_type']} stress test.",
        )

        if record["success"]:
            output = {
                "data": record["data"],
                "confidence": 0.90,
                "summary": f"Stress test ({params['test_type']}) complete.",
            }
        else:
            output = {
                "data": {},
                "confidence": 0.0,
                "summary": f"Stress test failed: {record['error']}",
            }

        return {
            "agent_outputs": {**state.get("agent_outputs", {}), "StressTestAgent": output},
            "tool_calls_log": state.get("tool_calls_log", []) + [record],
        }

    return stress_node

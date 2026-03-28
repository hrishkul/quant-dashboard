"""
Stress testing module — historical replay, custom shocks, Monte Carlo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


# ── Historical Replay ───────────────────────────────────────────


def historical_replay(
    returns: pd.DataFrame,
    weights: np.ndarray,
    crisis_start: str,
    crisis_end: str,
) -> dict[str, Any]:
    """
    Replay a historical crisis window on a given portfolio.

    Parameters
    ----------
    returns : DataFrame
        Full daily asset returns.
    weights : array-like
        Portfolio weights.
    crisis_start, crisis_end : str
        Date strings defining the crisis window (inclusive).

    Returns
    -------
    dict
        crisis_return, max_drawdown, daily_returns (list).
    """
    w = np.asarray(weights, dtype=float)
    mask = (returns.index >= crisis_start) & (returns.index <= crisis_end)
    crisis_returns = returns.loc[mask]

    if crisis_returns.empty:
        raise ValueError(
            f"No data found in crisis window {crisis_start} → {crisis_end}."
        )

    port_ret = crisis_returns.values @ w
    cum = np.cumprod(1 + port_ret)
    peak = np.maximum.accumulate(cum)
    drawdown = (cum - peak) / peak

    return {
        "crisis_start": crisis_start,
        "crisis_end": crisis_end,
        "crisis_total_return": float(cum[-1] - 1),
        "max_drawdown": float(drawdown.min()),
        "n_days": int(len(port_ret)),
        "daily_returns": port_ret.tolist(),
    }


# ── Predefined Crisis Windows ──────────────────────────────────

CRISIS_WINDOWS = {
    "GFC_2008": ("2008-09-01", "2009-03-31"),
    "COVID_2020": ("2020-02-15", "2020-04-15"),
    "DOT_COM_2000": ("2000-03-01", "2002-10-31"),
    "EURO_DEBT_2011": ("2011-07-01", "2011-12-31"),
}


def replay_named_crisis(
    returns: pd.DataFrame,
    weights: np.ndarray,
    crisis_name: str,
) -> dict[str, Any]:
    """Replay a named crisis (e.g. 'GFC_2008', 'COVID_2020')."""
    if crisis_name not in CRISIS_WINDOWS:
        available = ", ".join(CRISIS_WINDOWS.keys())
        raise ValueError(
            f"Unknown crisis '{crisis_name}'. Available: {available}"
        )
    start, end = CRISIS_WINDOWS[crisis_name]
    return historical_replay(returns, weights, start, end)


# ── Custom Shock ────────────────────────────────────────────────


def custom_shock(
    returns: pd.DataFrame,
    weights: np.ndarray,
    shocks: dict[str, float],
) -> dict[str, Any]:
    """
    Apply a custom one-day shock to specific assets.

    Parameters
    ----------
    returns : DataFrame
        Daily asset returns (used for column alignment).
    weights : array-like
        Portfolio weights.
    shocks : dict
        Mapping of ticker → shock magnitude (e.g. {"AAPL": -0.10}).

    Returns
    -------
    dict
        portfolio_shock, per_asset_contribution.
    """
    w = np.asarray(weights, dtype=float)
    shock_vector = np.zeros(len(returns.columns))

    for ticker, shock_val in shocks.items():
        if ticker not in returns.columns:
            raise ValueError(f"Ticker '{ticker}' not in returns columns.")
        idx = list(returns.columns).index(ticker)
        shock_vector[idx] = shock_val

    port_shock = float(w @ shock_vector)
    contributions = {
        col: float(w[i] * shock_vector[i])
        for i, col in enumerate(returns.columns)
    }

    return {
        "portfolio_shock": port_shock,
        "per_asset_contribution": contributions,
        "applied_shocks": shocks,
    }


# ── Monte Carlo Simulation ─────────────────────────────────────


def monte_carlo_simulation(
    returns: pd.DataFrame,
    weights: np.ndarray,
    n_simulations: int = 10_000,
    n_days: int = 252,
    seed: int | None = 42,
) -> dict[str, Any]:
    """
    Monte Carlo simulation of portfolio returns.

    Assumes returns follow a multivariate normal distribution
    parameterized by historical mean and covariance.

    Parameters
    ----------
    returns : DataFrame
        Daily asset returns.
    weights : array-like
        Portfolio weights.
    n_simulations : int
        Number of simulation paths.
    n_days : int
        Horizon in trading days.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    dict
        mean, std, percentiles (1%, 5%, 25%, 50%, 75%, 95%, 99%),
        worst_case, best_case.
    """
    w = np.asarray(weights, dtype=float)
    rng = np.random.default_rng(seed)

    mu = returns.mean().values
    cov = returns.cov().values

    # Simulate daily returns: (n_simulations × n_days × n_assets)
    sim_returns = rng.multivariate_normal(mu, cov, size=(n_simulations, n_days))

    # Portfolio daily returns per path: (n_simulations × n_days)
    port_daily = sim_returns @ w

    # Terminal wealth per path (growth of $1)
    terminal = np.prod(1 + port_daily, axis=1)
    total_returns = terminal - 1

    percentiles = {
        f"p{p}": float(np.percentile(total_returns, p))
        for p in [1, 5, 25, 50, 75, 95, 99]
    }

    return {
        "n_simulations": n_simulations,
        "n_days": n_days,
        "mean_return": float(total_returns.mean()),
        "std_return": float(total_returns.std()),
        "worst_case": float(total_returns.min()),
        "best_case": float(total_returns.max()),
        "percentiles": percentiles,
    }

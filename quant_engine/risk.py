"""
Risk module — portfolio and asset risk metrics.

All functions are purely deterministic and operate on numpy/pandas inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── Volatility ──────────────────────────────────────────────────


def annualized_volatility(
    returns: pd.DataFrame,
    weights: np.ndarray,
    trading_days: int = 252,
) -> float:
    """
    Annualized portfolio volatility.

    Parameters
    ----------
    returns : DataFrame
        Daily asset returns (n_days × n_assets).
    weights : array-like
        Portfolio weights.
    trading_days : int
        Annualization factor.

    Returns
    -------
    float
        Annualized standard deviation of portfolio returns.
    """
    w = np.asarray(weights, dtype=float)
    cov = returns.cov().values
    port_var = w @ cov @ w
    return float(np.sqrt(port_var * trading_days))


# ── Beta ────────────────────────────────────────────────────────


def beta(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """
    Portfolio beta vs a benchmark.

    β = Cov(Rp, Rb) / Var(Rb)
    """
    aligned = pd.concat(
        [portfolio_returns, benchmark_returns], axis=1, join="inner"
    ).dropna()
    if aligned.shape[1] != 2:
        raise ValueError("Could not align portfolio and benchmark returns.")
    cov_matrix = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])
    return float(cov_matrix[0, 1] / cov_matrix[1, 1])


# ── Correlation ─────────────────────────────────────────────────


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Pearson correlation matrix."""
    return returns.corr()


# ── Drawdown ────────────────────────────────────────────────────


def max_drawdown(cumulative: pd.Series) -> float:
    """
    Maximum drawdown from peak to trough.

    Parameters
    ----------
    cumulative : Series
        Cumulative return series (e.g. growth of $1).

    Returns
    -------
    float
        Maximum drawdown (negative number between -1 and 0).
    """
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    return float(drawdown.min())


# ── Value-at-Risk ───────────────────────────────────────────────


def value_at_risk(
    returns: pd.Series | np.ndarray,
    confidence: float = 0.95,
) -> float:
    """
    Historical Value-at-Risk.

    Parameters
    ----------
    returns : Series or array
        Daily returns.
    confidence : float
        Confidence level (e.g. 0.95 for 95 %).

    Returns
    -------
    float
        VaR (negative number).
    """
    arr = np.asarray(returns)
    return float(np.percentile(arr, (1 - confidence) * 100))


# ── Expected Shortfall ──────────────────────────────────────────


def expected_shortfall(
    returns: pd.Series | np.ndarray,
    confidence: float = 0.95,
) -> float:
    """
    Expected Shortfall (Conditional VaR) — mean of losses beyond VaR.

    Returns
    -------
    float
        CVaR (negative number).
    """
    arr = np.asarray(returns)
    var = value_at_risk(arr, confidence)
    tail = arr[arr <= var]
    if len(tail) == 0:
        return var
    return float(tail.mean())


# ── Concentration ───────────────────────────────────────────────


def concentration_index(weights: np.ndarray) -> float:
    """
    Herfindahl–Hirschman Index (HHI) of portfolio weights.

    Ranges from 1/n (perfectly diversified) to 1 (single asset).
    """
    w = np.asarray(weights, dtype=float)
    return float(np.sum(w ** 2))


# ── Sharpe Ratio ────────────────────────────────────────────────


def sharpe_ratio(
    returns: pd.Series | np.ndarray,
    risk_free_rate: float = 0.0,
    trading_days: int = 252,
) -> float:
    """
    Annualized Sharpe ratio.

    Parameters
    ----------
    returns : Series or array
        Daily returns.
    risk_free_rate : float
        Annual risk-free rate (default 0).
    trading_days : int
        Annualization factor.

    Returns
    -------
    float
        Sharpe ratio.
    """
    arr = np.asarray(returns, dtype=float)
    excess = arr - risk_free_rate / trading_days
    if np.std(excess, ddof=1) == 0:
        return 0.0
    return float(
        np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(trading_days)
    )

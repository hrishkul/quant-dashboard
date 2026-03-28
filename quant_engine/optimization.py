"""
Optimization module — mean-variance, max Sharpe, min variance, risk parity.

Uses cvxpy for convex programs and iterative ERC for risk parity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import cvxpy as cp


def _annualize(returns: pd.DataFrame, trading_days: int = 252):
    """Compute annualized mean returns and covariance."""
    mu = returns.mean().values * trading_days
    cov = returns.cov().values * trading_days
    return mu, cov


# ── Mean-Variance Optimization ──────────────────────────────────


def mean_variance_optimize(
    returns: pd.DataFrame,
    target_return: float,
    trading_days: int = 252,
) -> np.ndarray:
    """
    Mean-variance optimization: minimize portfolio variance for a target return.

    Parameters
    ----------
    returns : DataFrame
        Daily asset returns.
    target_return : float
        Desired annualized portfolio return.
    trading_days : int
        Annualization factor.

    Returns
    -------
    np.ndarray
        Optimal weights (long-only, sum-to-one).
    """
    mu, cov = _annualize(returns, trading_days)
    n = len(mu)

    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(cov))
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        mu @ w >= target_return,
    ]
    prob = cp.Problem(cp.Minimize(risk), constraints)
    prob.solve(solver=cp.SCS, verbose=False)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Optimization failed: {prob.status}")

    weights = np.array(w.value).flatten()
    weights = np.maximum(weights, 0)  # clip small negatives
    weights /= weights.sum()
    return weights


# ── Max Sharpe Portfolio ────────────────────────────────────────


def max_sharpe(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    trading_days: int = 252,
) -> np.ndarray:
    """
    Find the maximum Sharpe ratio portfolio via the Markowitz tangent portfolio.

    Uses the reformulation by Cornuejols & Tütüncü:
    minimize  y^T Σ y
    subject to (μ - r_f)^T y = 1, y >= 0
    then w = y / sum(y).

    Parameters
    ----------
    returns : DataFrame
        Daily asset returns.
    risk_free_rate : float
        Annual risk-free rate.
    trading_days : int
        Annualization factor.

    Returns
    -------
    np.ndarray
        Optimal weights.
    """
    mu, cov = _annualize(returns, trading_days)
    excess_mu = mu - risk_free_rate
    n = len(mu)

    y = cp.Variable(n)
    risk = cp.quad_form(y, cp.psd_wrap(cov))
    constraints = [
        excess_mu @ y == 1,
        y >= 0,
    ]
    prob = cp.Problem(cp.Minimize(risk), constraints)
    prob.solve(solver=cp.SCS, verbose=False)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Max-Sharpe optimization failed: {prob.status}")

    y_val = np.array(y.value).flatten()
    y_val = np.maximum(y_val, 0)
    weights = y_val / y_val.sum()
    return weights


# ── Minimum Variance Portfolio ──────────────────────────────────


def min_variance(
    returns: pd.DataFrame,
    trading_days: int = 252,
) -> np.ndarray:
    """
    Global minimum variance portfolio.

    Parameters
    ----------
    returns : DataFrame
        Daily asset returns.

    Returns
    -------
    np.ndarray
        Optimal weights (long-only, sum-to-one).
    """
    _, cov = _annualize(returns, trading_days)
    n = cov.shape[0]

    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(cov))
    constraints = [cp.sum(w) == 1, w >= 0]
    prob = cp.Problem(cp.Minimize(risk), constraints)
    prob.solve(solver=cp.SCS, verbose=False)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Min-variance optimization failed: {prob.status}")

    weights = np.array(w.value).flatten()
    weights = np.maximum(weights, 0)
    weights /= weights.sum()
    return weights


# ── Risk Parity ─────────────────────────────────────────────────


def risk_parity(
    returns: pd.DataFrame,
    trading_days: int = 252,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> np.ndarray:
    """
    Risk parity (Equal Risk Contribution) portfolio.

    Uses the Spinu (2013) convex formulation:
        minimize  0.5 * x^T Σ x  -  Σ_i  b_i * ln(x_i)
    where b_i = 1/n (equal budget). Then w = x / sum(x).

    This is solved via Newton's method and is guaranteed to converge.

    Parameters
    ----------
    returns : DataFrame
        Daily asset returns.
    trading_days : int
        Annualization factor.
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence tolerance.

    Returns
    -------
    np.ndarray
        Risk-parity weights (long-only, sum-to-one).
    """
    _, cov = _annualize(returns, trading_days)
    n = cov.shape[0]
    budget = np.ones(n) / n  # equal risk budget

    # Initialize with inverse-volatility weights
    vols = np.sqrt(np.diag(cov))
    x = (1.0 / vols)
    x = x / x.sum()

    for _ in range(max_iter):
        # Gradient: Σx - b/x
        sigma_x = cov @ x
        grad = sigma_x - budget / x

        # Hessian: Σ + diag(b / x^2)
        hess = cov + np.diag(budget / (x ** 2))

        # Newton step
        dx = np.linalg.solve(hess, -grad)
        
        # Damped step to stay positive
        alpha = 1.0
        for _ in range(20):  # line search
            x_new = x + alpha * dx
            if np.all(x_new > 0):
                break
            alpha *= 0.5
        else:
            break

        x = x + alpha * dx
        x = np.maximum(x, 1e-12)

        if np.max(np.abs(alpha * dx)) < tol:
            break

    # Normalize to weights
    w = x / x.sum()
    return w


# ── Efficient Frontier ──────────────────────────────────────────


def efficient_frontier(
    returns: pd.DataFrame,
    n_points: int = 50,
    trading_days: int = 252,
) -> pd.DataFrame:
    """
    Trace the efficient frontier.

    Parameters
    ----------
    returns : DataFrame
        Daily asset returns.
    n_points : int
        Number of points along the frontier.

    Returns
    -------
    DataFrame
        Columns: target_return, volatility, sharpe
    """
    mu, cov = _annualize(returns, trading_days)
    min_ret = float(mu.min())
    max_ret = float(mu.max())

    targets = np.linspace(min_ret, max_ret, n_points)
    results = []

    for tr in targets:
        try:
            w = mean_variance_optimize(returns, tr, trading_days)
            vol = float(np.sqrt(w @ cov @ w))
            port_ret = float(mu @ w)
            sharpe = port_ret / vol if vol > 0 else 0.0
            results.append(
                {"target_return": port_ret, "volatility": vol, "sharpe": sharpe}
            )
        except RuntimeError:
            continue

    return pd.DataFrame(results)

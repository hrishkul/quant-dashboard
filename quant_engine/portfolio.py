"""
Portfolio module — construction, return computation, and rebalancing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Portfolio:
    """
    Represents a portfolio with tickers, weights, and optional return data.

    Attributes
    ----------
    tickers : list[str]
        Ticker symbols.
    weights : np.ndarray
        Portfolio weights (must sum to 1).
    returns : pd.DataFrame | None
        Daily returns matrix (columns aligned with tickers).
    name : str
        Human-readable portfolio label.
    """

    tickers: list[str]
    weights: np.ndarray
    returns: pd.DataFrame | None = None
    name: str = "Portfolio"

    def __post_init__(self) -> None:
        self.weights = np.asarray(self.weights, dtype=float)
        _validate_weights(self.weights, self.tickers)

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    def set_returns(self, returns: pd.DataFrame) -> None:
        """Attach a returns DataFrame (columns must match tickers)."""
        missing = set(self.tickers) - set(returns.columns)
        if missing:
            raise ValueError(f"Returns DataFrame missing columns: {missing}")
        self.returns = returns[self.tickers]

    def portfolio_returns(self) -> pd.Series:
        """Weighted portfolio return series."""
        if self.returns is None:
            raise ValueError("Returns not set. Call set_returns() first.")
        return portfolio_return(self.weights, self.returns)


# ── Standalone functions ────────────────────────────────────────


def _validate_weights(weights: np.ndarray, tickers: list[str]) -> None:
    """Ensure weights are valid."""
    if len(weights) != len(tickers):
        raise ValueError(
            f"Weight count ({len(weights)}) != ticker count ({len(tickers)})"
        )
    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"Weights must sum to 1.0, got {weights.sum():.6f}"
        )
    if np.any(weights < -1e-9):
        raise ValueError("Negative weights not allowed in long-only portfolio.")


def portfolio_return(weights: np.ndarray, returns: pd.DataFrame) -> pd.Series:
    """
    Compute daily portfolio returns as the weighted sum of asset returns.

    Parameters
    ----------
    weights : array-like, shape (n_assets,)
    returns : DataFrame, shape (n_days, n_assets)

    Returns
    -------
    Series
        Daily portfolio returns.
    """
    w = np.asarray(weights, dtype=float)
    port_ret = returns.values @ w
    return pd.Series(port_ret, index=returns.index, name="portfolio_return")


def cumulative_return(returns: pd.Series) -> pd.Series:
    """
    Compute the cumulative return series (growth of $1).

    Parameters
    ----------
    returns : Series
        Daily return series.

    Returns
    -------
    Series
        Cumulative return (starts at 1.0).
    """
    return (1 + returns).cumprod()


def rebalance(
    weights: np.ndarray,
    prices: pd.DataFrame,
    freq: str = "MS",
) -> pd.DataFrame:
    """
    Simulate periodic rebalancing of a portfolio.

    At the start of each period (defined by `freq`), the portfolio
    is reset to the target weights.

    Parameters
    ----------
    weights : array-like, shape (n_assets,)
        Target weights.
    prices : DataFrame
        Aligned price matrix.
    freq : str
        Rebalance frequency (pandas offset alias, default "MS" = month start).

    Returns
    -------
    DataFrame
        Columns: daily_return, cumulative_return, rebalance_flag
    """
    w = np.asarray(weights, dtype=float)
    returns = prices.pct_change().iloc[1:]

    rebal_dates = pd.date_range(
        start=returns.index[0], end=returns.index[-1], freq=freq
    )

    current_w = w.copy()
    daily_returns = []
    flags = []

    for dt in returns.index:
        day_ret = returns.loc[dt].values
        port_ret = float(current_w @ day_ret)
        daily_returns.append(port_ret)

        # Update weights based on drift
        current_w = current_w * (1 + day_ret)
        current_w = current_w / current_w.sum()  # normalize

        if dt in rebal_dates:
            current_w = w.copy()
            flags.append(True)
        else:
            flags.append(False)

    result = pd.DataFrame(
        {
            "daily_return": daily_returns,
            "rebalance_flag": flags,
        },
        index=returns.index,
    )
    result["cumulative_return"] = cumulative_return(
        pd.Series(daily_returns, index=returns.index)
    )
    return result

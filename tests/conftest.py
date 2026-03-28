"""
conftest.py — shared pytest fixtures for the test suite.

Provides reusable synthetic and real data fixtures so individual
test modules don't duplicate setup logic.
"""

import numpy as np
import pandas as pd
import pytest


# ── Synthetic data fixtures (no network required) ──────────────


@pytest.fixture
def synthetic_prices() -> pd.DataFrame:
    """
    Generate a deterministic synthetic price DataFrame for 3 assets
    over 252 trading days (~1 year).
    """
    rng = np.random.default_rng(42)
    n_days = 252
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    # Geometric Brownian Motion-like prices
    assets = {}
    for ticker, drift, vol in [("A", 0.0003, 0.015), ("B", 0.0001, 0.020), ("C", 0.0005, 0.010)]:
        log_returns = drift + vol * rng.standard_normal(n_days)
        prices_arr = 100 * np.exp(np.cumsum(log_returns))
        assets[ticker] = prices_arr

    return pd.DataFrame(assets, index=dates)


@pytest.fixture
def synthetic_returns(synthetic_prices: pd.DataFrame) -> pd.DataFrame:
    """Daily returns from synthetic prices."""
    return synthetic_prices.pct_change().iloc[1:]


@pytest.fixture
def equal_weights() -> np.ndarray:
    """Equal weights for 3 assets."""
    return np.array([1 / 3, 1 / 3, 1 / 3])


@pytest.fixture
def benchmark_returns(synthetic_returns: pd.DataFrame) -> pd.Series:
    """Benchmark = equal-weight average of all synthetic assets."""
    return synthetic_returns.mean(axis=1).rename("benchmark")

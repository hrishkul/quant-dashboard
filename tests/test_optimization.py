"""
Tests for quant_engine.optimization module.
"""

import numpy as np
import pandas as pd
import pytest

from quant_engine.optimization import (
    mean_variance_optimize,
    max_sharpe,
    min_variance,
    risk_parity,
    efficient_frontier,
)
from quant_engine.portfolio import portfolio_return
from quant_engine.risk import annualized_volatility, sharpe_ratio


class TestMeanVarianceOptimize:
    """Tests for mean_variance_optimize."""

    def test_weights_sum_to_one(self, synthetic_returns: pd.DataFrame):
        """Optimal weights should sum to 1."""
        target = float(synthetic_returns.mean().mean() * 252)
        w = mean_variance_optimize(synthetic_returns, target)
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-4)

    def test_long_only(self, synthetic_returns: pd.DataFrame):
        """All weights should be non-negative."""
        target = float(synthetic_returns.mean().mean() * 252)
        w = mean_variance_optimize(synthetic_returns, target)
        assert np.all(w >= -1e-6)


class TestMaxSharpe:
    """Tests for max_sharpe."""

    def test_weights_sum_to_one(self, synthetic_returns: pd.DataFrame):
        """Max-Sharpe weights should sum to 1."""
        w = max_sharpe(synthetic_returns, risk_free_rate=0.0)
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-4)

    def test_improves_over_equal_weight(self, synthetic_returns: pd.DataFrame):
        """Max-Sharpe portfolio should have higher Sharpe than equal weight."""
        eq_w = np.ones(synthetic_returns.shape[1]) / synthetic_returns.shape[1]
        opt_w = max_sharpe(synthetic_returns, risk_free_rate=0.0)

        eq_ret = portfolio_return(eq_w, synthetic_returns)
        opt_ret = portfolio_return(opt_w, synthetic_returns)

        eq_sharpe = sharpe_ratio(eq_ret)
        opt_sharpe = sharpe_ratio(opt_ret)
        assert opt_sharpe >= eq_sharpe - 0.01  # small tolerance


class TestMinVariance:
    """Tests for min_variance."""

    def test_weights_sum_to_one(self, synthetic_returns: pd.DataFrame):
        """Min-variance weights should sum to 1."""
        w = min_variance(synthetic_returns)
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-4)

    def test_lower_vol_than_equal(self, synthetic_returns: pd.DataFrame):
        """Min-variance portfolio should have ≤ volatility vs equal weight."""
        eq_w = np.ones(synthetic_returns.shape[1]) / synthetic_returns.shape[1]
        opt_w = min_variance(synthetic_returns)

        eq_vol = annualized_volatility(synthetic_returns, eq_w)
        opt_vol = annualized_volatility(synthetic_returns, opt_w)
        assert opt_vol <= eq_vol + 1e-4


class TestRiskParity:
    """Tests for risk_parity."""

    def test_weights_sum_to_one(self, synthetic_returns: pd.DataFrame):
        """Risk-parity weights should sum to 1."""
        w = risk_parity(synthetic_returns)
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-4)

    def test_all_positive(self, synthetic_returns: pd.DataFrame):
        """Risk-parity weights should all be positive."""
        w = risk_parity(synthetic_returns)
        assert np.all(w > 0)

    def test_equal_risk_contribution(self, synthetic_returns: pd.DataFrame):
        """Each asset should contribute roughly equally to portfolio risk."""
        w = risk_parity(synthetic_returns)
        cov = synthetic_returns.cov().values * 252
        sigma_w = cov @ w
        risk_contrib = w * sigma_w
        # Normalize
        rc_pct = risk_contrib / risk_contrib.sum()
        target = 1.0 / len(w)
        np.testing.assert_allclose(rc_pct, target, atol=0.05)


class TestEfficientFrontier:
    """Tests for efficient_frontier."""

    def test_returns_dataframe(self, synthetic_returns: pd.DataFrame):
        """Should return a DataFrame with expected columns."""
        ef = efficient_frontier(synthetic_returns, n_points=10)
        assert isinstance(ef, pd.DataFrame)
        assert "target_return" in ef.columns
        assert "volatility" in ef.columns
        assert "sharpe" in ef.columns

    def test_convexity(self, synthetic_returns: pd.DataFrame):
        """Frontier should be roughly convex (vol should not decrease then increase erratically)."""
        ef = efficient_frontier(synthetic_returns, n_points=20)
        if len(ef) < 3:
            pytest.skip("Too few frontier points")
        # Volatility should generally increase as target return increases
        # (except near the minimum variance point)
        vols = ef.sort_values("target_return")["volatility"].values
        # After the min-vol point, volatility should be non-decreasing
        min_idx = np.argmin(vols)
        upper_vols = vols[min_idx:]
        diffs = np.diff(upper_vols)
        # Allow small violations due to solver tolerance
        assert np.all(diffs >= -0.005), f"Non-convex frontier: {diffs}"

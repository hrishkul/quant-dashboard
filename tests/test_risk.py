"""
Tests for quant_engine.risk module.
"""

import numpy as np
import pandas as pd
import pytest

from quant_engine.risk import (
    annualized_volatility,
    beta,
    correlation_matrix,
    max_drawdown,
    value_at_risk,
    expected_shortfall,
    concentration_index,
    sharpe_ratio,
)
from quant_engine.portfolio import portfolio_return, cumulative_return


class TestVolatility:
    """Tests for annualized_volatility."""

    def test_positive(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Volatility should be positive."""
        vol = annualized_volatility(synthetic_returns, equal_weights)
        assert vol > 0

    def test_single_asset_vol(self, synthetic_returns: pd.DataFrame):
        """Single-asset portfolio vol should match asset vol."""
        w = np.array([1.0, 0.0, 0.0])
        vol = annualized_volatility(synthetic_returns, w)
        asset_vol = synthetic_returns["A"].std() * np.sqrt(252)
        # Should be close (exact match depends on covariance formula)
        np.testing.assert_allclose(vol, asset_vol, rtol=0.05)


class TestBeta:
    """Tests for beta."""

    def test_benchmark_vs_itself(self, benchmark_returns: pd.Series):
        """Beta of a series vs itself should be ~1.0."""
        b = beta(benchmark_returns, benchmark_returns)
        np.testing.assert_allclose(b, 1.0, atol=1e-10)

    def test_positive_beta(
        self,
        synthetic_returns: pd.DataFrame,
        equal_weights: np.ndarray,
        benchmark_returns: pd.Series,
    ):
        """Portfolio of correlated assets should have positive beta."""
        pr = portfolio_return(equal_weights, synthetic_returns)
        b = beta(pr, benchmark_returns)
        assert b > 0


class TestCorrelation:
    """Tests for correlation_matrix."""

    def test_diagonal_ones(self, synthetic_returns: pd.DataFrame):
        """Diagonal of correlation matrix should be 1.0."""
        corr = correlation_matrix(synthetic_returns)
        np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-10)

    def test_symmetric(self, synthetic_returns: pd.DataFrame):
        """Correlation matrix should be symmetric."""
        corr = correlation_matrix(synthetic_returns)
        np.testing.assert_allclose(corr.values, corr.values.T, atol=1e-10)

    def test_bounded(self, synthetic_returns: pd.DataFrame):
        """All correlations should be in [-1, 1]."""
        corr = correlation_matrix(synthetic_returns)
        assert corr.values.min() >= -1.0 - 1e-10
        assert corr.values.max() <= 1.0 + 1e-10


class TestMaxDrawdown:
    """Tests for max_drawdown."""

    def test_range(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Max drawdown should be in [-1, 0]."""
        pr = portfolio_return(equal_weights, synthetic_returns)
        cum = cumulative_return(pr)
        mdd = max_drawdown(cum)
        assert -1.0 <= mdd <= 0.0

    def test_zero_for_monotone_increase(self):
        """Monotonically increasing series has zero drawdown."""
        cum = pd.Series([1.0, 1.1, 1.2, 1.3])
        mdd = max_drawdown(cum)
        assert mdd == 0.0


class TestValueAtRisk:
    """Tests for value_at_risk."""

    def test_negative(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Historical VaR at 95% should be negative."""
        pr = portfolio_return(equal_weights, synthetic_returns)
        var = value_at_risk(pr, confidence=0.95)
        assert var < 0

    def test_higher_confidence_worse(
        self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray
    ):
        """VaR at 99% should be more negative than at 95%."""
        pr = portfolio_return(equal_weights, synthetic_returns)
        var_95 = value_at_risk(pr, confidence=0.95)
        var_99 = value_at_risk(pr, confidence=0.99)
        assert var_99 <= var_95


class TestExpectedShortfall:
    """Tests for expected_shortfall."""

    def test_worse_than_var(
        self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray
    ):
        """CVaR should be at least as bad (low) as VaR."""
        pr = portfolio_return(equal_weights, synthetic_returns)
        var = value_at_risk(pr, confidence=0.95)
        es = expected_shortfall(pr, confidence=0.95)
        assert es <= var


class TestConcentrationIndex:
    """Tests for concentration_index (HHI)."""

    def test_equal_weights(self):
        """HHI of equal weights (n=3) should be 1/3."""
        w = np.array([1 / 3, 1 / 3, 1 / 3])
        hhi = concentration_index(w)
        np.testing.assert_allclose(hhi, 1 / 3, atol=1e-10)

    def test_single_concentration(self):
        """HHI of single-asset portfolio should be 1.0."""
        w = np.array([1.0, 0.0, 0.0])
        hhi = concentration_index(w)
        np.testing.assert_allclose(hhi, 1.0, atol=1e-10)


class TestSharpeRatio:
    """Tests for sharpe_ratio."""

    def test_finite(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Sharpe ratio should be a finite number."""
        pr = portfolio_return(equal_weights, synthetic_returns)
        sr = sharpe_ratio(pr)
        assert np.isfinite(sr)

    def test_zero_for_constant(self):
        """Constant returns should give Sharpe = 0."""
        rets = np.zeros(100)
        sr = sharpe_ratio(rets)
        assert sr == 0.0

"""
Tests for quant_engine.portfolio module.
"""

import numpy as np
import pandas as pd
import pytest

from quant_engine.portfolio import (
    Portfolio,
    portfolio_return,
    cumulative_return,
    rebalance,
)


class TestPortfolioDataclass:
    """Tests for the Portfolio dataclass."""

    def test_create_valid(self, synthetic_returns: pd.DataFrame):
        """Valid portfolio creation should succeed."""
        p = Portfolio(
            tickers=["A", "B", "C"],
            weights=np.array([1 / 3, 1 / 3, 1 / 3]),
        )
        assert p.n_assets == 3

    def test_weights_not_sum_to_one(self):
        """Weights that don't sum to ~1 should raise ValueError."""
        with pytest.raises(ValueError, match="sum to 1"):
            Portfolio(tickers=["A", "B"], weights=np.array([0.3, 0.3]))

    def test_negative_weights_rejected(self):
        """Negative weights should raise ValueError."""
        with pytest.raises(ValueError, match="Negative"):
            Portfolio(tickers=["A", "B"], weights=np.array([-0.5, 1.5]))

    def test_mismatch_count(self):
        """Mismatched ticker/weight counts should raise ValueError."""
        with pytest.raises(ValueError, match="ticker count"):
            Portfolio(tickers=["A", "B", "C"], weights=np.array([0.5, 0.5]))

    def test_set_returns(self, synthetic_returns: pd.DataFrame):
        """set_returns should attach the returns DataFrame."""
        p = Portfolio(tickers=["A", "B", "C"], weights=np.array([1 / 3, 1 / 3, 1 / 3]))
        p.set_returns(synthetic_returns)
        assert p.returns is not None

    def test_portfolio_returns_method(
        self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray
    ):
        """portfolio_returns() should return a Series with correct length."""
        p = Portfolio(tickers=["A", "B", "C"], weights=equal_weights)
        p.set_returns(synthetic_returns)
        pr = p.portfolio_returns()
        assert isinstance(pr, pd.Series)
        assert len(pr) == len(synthetic_returns)


class TestPortfolioReturn:
    """Tests for the portfolio_return function."""

    def test_equal_weight_average(self):
        """Equal-weight portfolio return = mean of asset returns."""
        rets = pd.DataFrame({"A": [0.01, -0.02], "B": [0.03, 0.01]})
        w = np.array([0.5, 0.5])
        pr = portfolio_return(w, rets)
        expected = np.array([0.02, -0.005])
        np.testing.assert_allclose(pr.values, expected, atol=1e-10)

    def test_output_shape(
        self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray
    ):
        """Output should be a 1-D Series with same length as returns."""
        pr = portfolio_return(equal_weights, synthetic_returns)
        assert pr.shape == (len(synthetic_returns),)


class TestCumulativeReturn:
    """Tests for cumulative_return."""

    def test_starts_near_one(self):
        """Cumulative return of a flat series should stay near 1."""
        rets = pd.Series([0.0, 0.0, 0.0])
        cum = cumulative_return(rets)
        np.testing.assert_allclose(cum.values, [1.0, 1.0, 1.0])

    def test_positive_growth(self):
        """Cumulative return should grow with positive returns."""
        rets = pd.Series([0.01, 0.02, 0.03])
        cum = cumulative_return(rets)
        assert cum.iloc[-1] > 1.0
        # Should be monotonically increasing
        assert all(cum.diff().dropna() > 0)


class TestRebalance:
    """Tests for the rebalance function."""

    def test_output_columns(
        self, synthetic_prices: pd.DataFrame, equal_weights: np.ndarray
    ):
        """Rebalance output should have expected columns."""
        result = rebalance(equal_weights, synthetic_prices, freq="MS")
        assert "daily_return" in result.columns
        assert "cumulative_return" in result.columns
        assert "rebalance_flag" in result.columns

    def test_rebalance_flags_present(
        self, synthetic_prices: pd.DataFrame, equal_weights: np.ndarray
    ):
        """At least one rebalance flag should be True."""
        result = rebalance(equal_weights, synthetic_prices, freq="MS")
        assert result["rebalance_flag"].any()

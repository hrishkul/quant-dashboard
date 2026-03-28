"""
Tests for quant_engine.stress module.
"""

import numpy as np
import pandas as pd
import pytest

from quant_engine.stress import (
    historical_replay,
    custom_shock,
    monte_carlo_simulation,
)


class TestHistoricalReplay:
    """Tests for historical_replay."""

    def test_returns_dict(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Should return a dict with expected keys."""
        start = str(synthetic_returns.index[10].date())
        end = str(synthetic_returns.index[50].date())
        result = historical_replay(synthetic_returns, equal_weights, start, end)

        assert "crisis_total_return" in result
        assert "max_drawdown" in result
        assert "n_days" in result
        assert "daily_returns" in result

    def test_correct_day_count(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Day count should match the crisis window slice."""
        start = str(synthetic_returns.index[10].date())
        end = str(synthetic_returns.index[50].date())
        result = historical_replay(synthetic_returns, equal_weights, start, end)

        # Days in the window
        mask = (synthetic_returns.index >= start) & (synthetic_returns.index <= end)
        expected_days = mask.sum()
        assert result["n_days"] == expected_days

    def test_empty_window_raises(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Empty crisis window should raise ValueError."""
        with pytest.raises(ValueError, match="No data found"):
            historical_replay(
                synthetic_returns, equal_weights, "1990-01-01", "1990-12-31"
            )


class TestCustomShock:
    """Tests for custom_shock."""

    def test_single_shock(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """A -10% shock on one asset should affect the portfolio proportionally."""
        result = custom_shock(
            synthetic_returns, equal_weights, {"A": -0.10}
        )
        expected_portfolio_shock = (1 / 3) * (-0.10)
        np.testing.assert_allclose(
            result["portfolio_shock"], expected_portfolio_shock, atol=1e-10
        )

    def test_unknown_ticker_raises(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Unknown ticker should raise ValueError."""
        with pytest.raises(ValueError, match="not in returns columns"):
            custom_shock(
                synthetic_returns, equal_weights, {"UNKNOWN": -0.20}
            )

    def test_zero_shock(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Zero shocks should produce zero portfolio impact."""
        result = custom_shock(
            synthetic_returns, equal_weights, {"A": 0.0, "B": 0.0}
        )
        assert result["portfolio_shock"] == 0.0


class TestMonteCarloSimulation:
    """Tests for monte_carlo_simulation."""

    def test_returns_dict(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Should return a dict with expected keys."""
        result = monte_carlo_simulation(
            synthetic_returns, equal_weights, n_simulations=100, n_days=20
        )
        assert "mean_return" in result
        assert "std_return" in result
        assert "worst_case" in result
        assert "best_case" in result
        assert "percentiles" in result

    def test_percentile_ordering(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Percentiles should be in increasing order."""
        result = monte_carlo_simulation(
            synthetic_returns, equal_weights, n_simulations=1000, n_days=20
        )
        pcts = result["percentiles"]
        values = [pcts[f"p{p}"] for p in [1, 5, 25, 50, 75, 95, 99]]
        for i in range(len(values) - 1):
            assert values[i] <= values[i + 1] + 1e-6

    def test_reproducible(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Same seed should give identical results."""
        kwargs = dict(
            returns=synthetic_returns,
            weights=equal_weights,
            n_simulations=100,
            n_days=20,
            seed=123,
        )
        r1 = monte_carlo_simulation(**kwargs)
        r2 = monte_carlo_simulation(**kwargs)
        assert r1["mean_return"] == r2["mean_return"]

    def test_worst_less_than_best(self, synthetic_returns: pd.DataFrame, equal_weights: np.ndarray):
        """Worst case should be less than best case."""
        result = monte_carlo_simulation(
            synthetic_returns, equal_weights, n_simulations=500, n_days=20
        )
        assert result["worst_case"] < result["best_case"]

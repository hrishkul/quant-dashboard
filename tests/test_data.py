"""
Tests for the data layer — validator functions.

These tests use synthetic data (no network calls).
"""

import numpy as np
import pandas as pd
import pytest

from data.validator import compute_returns, validate_returns, align_dates


class TestComputeReturns:
    """Tests for compute_returns."""

    def test_correct_shape(self, synthetic_prices: pd.DataFrame):
        """Returns should have one fewer row than prices."""
        rets = compute_returns(synthetic_prices)
        assert len(rets) == len(synthetic_prices) - 1
        assert list(rets.columns) == list(synthetic_prices.columns)

    def test_no_nans(self, synthetic_prices: pd.DataFrame):
        """Computed returns should have no NaN values."""
        rets = compute_returns(synthetic_prices)
        assert not rets.isna().any().any()

    def test_realistic_range(self, synthetic_prices: pd.DataFrame):
        """All daily returns should be within ±30%."""
        rets = compute_returns(synthetic_prices)
        assert rets.abs().max().max() < 0.30

    def test_empty_raises(self):
        """Empty DataFrame should raise ValueError."""
        with pytest.raises(ValueError, match="at least 2 rows"):
            compute_returns(pd.DataFrame())

    def test_single_row_raises(self):
        """Single-row DataFrame should raise ValueError."""
        df = pd.DataFrame({"A": [100.0]}, index=pd.DatetimeIndex(["2022-01-03"]))
        with pytest.raises(ValueError, match="at least 2 rows"):
            compute_returns(df)


class TestValidateReturns:
    """Tests for validate_returns."""

    def test_valid_returns_pass(self, synthetic_returns: pd.DataFrame):
        """Valid synthetic returns should pass validation."""
        validate_returns(synthetic_returns)  # should not raise

    def test_nan_raises(self):
        """NaN in returns should raise ValueError."""
        df = pd.DataFrame({"A": [0.01, np.nan, 0.02]})
        with pytest.raises(ValueError, match="NaN"):
            validate_returns(df)

    def test_extreme_return_raises(self):
        """Returns beyond ±30% should raise ValueError."""
        df = pd.DataFrame({"A": [0.01, 0.50, -0.02]})
        with pytest.raises(ValueError, match="exceed"):
            validate_returns(df)

    def test_allow_nan_flag(self):
        """allow_nan=True should skip NaN check."""
        df = pd.DataFrame({"A": [0.01, np.nan, 0.02]})
        validate_returns(df, allow_nan=True)  # should not raise


class TestAlignDates:
    """Tests for align_dates."""

    def test_inner_join(self):
        """Alignment should keep only shared dates."""
        idx1 = pd.DatetimeIndex(["2022-01-03", "2022-01-04", "2022-01-05"])
        idx2 = pd.DatetimeIndex(["2022-01-04", "2022-01-05", "2022-01-06"])
        df1 = pd.DataFrame({"A": [1, 2, 3]}, index=idx1)
        df2 = pd.DataFrame({"B": [4, 5, 6]}, index=idx2)

        aligned = align_dates([df1, df2])
        assert len(aligned[0]) == 2
        assert len(aligned[1]) == 2
        assert aligned[0].index.equals(aligned[1].index)

    def test_empty_input(self):
        """Empty list should return empty list."""
        assert align_dates([]) == []

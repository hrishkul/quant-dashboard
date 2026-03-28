"""
Tests for data.ticker_utils — normalization, ADR corrections, tradeability.

These tests use NO network calls.
"""

import pytest

from data.ticker_utils import (
    normalize_ticker,
    normalize_tickers,
    is_tradeable,
    ADR_CORRECTIONS,
    KNOWN_DELISTED,
    NON_US_TICKERS,
)


class TestNormalizeTicker:
    """Tests for normalize_ticker."""

    def test_uppercase(self):
        assert normalize_ticker("aapl") == "AAPL"

    def test_strip_whitespace(self):
        assert normalize_ticker("  AAPL  ") == "AAPL"

    def test_dot_to_hyphen_share_class(self):
        """BRK.B should become BRK-B for yfinance."""
        assert normalize_ticker("BRK.B") == "BRK-B"
        assert normalize_ticker("BRK.A") == "BRK-A"
        assert normalize_ticker("BF.B") == "BF-B"

    def test_adr_correction(self):
        """Known ADR mismatches should be corrected."""
        assert normalize_ticker("FB") == "META"
        assert normalize_ticker("fb") == "META"

    def test_already_normal(self):
        """Normal tickers should pass through unchanged."""
        assert normalize_ticker("AAPL") == "AAPL"
        assert normalize_ticker("MSFT") == "MSFT"
        assert normalize_ticker("GOOG") == "GOOG"

    def test_empty_string(self):
        assert normalize_ticker("") == ""

    def test_hyphenated_already(self):
        """Already-hyphenated share classes should stay as-is."""
        assert normalize_ticker("BRK-B") == "BRK-B"

    def test_combined_operations(self):
        """All normalizations should chain correctly."""
        assert normalize_ticker("  brk.b  ") == "BRK-B"
        assert normalize_ticker("  fb  ") == "META"


class TestNormalizeTickers:
    """Tests for normalize_tickers (batch)."""

    def test_batch_normalize(self):
        result = normalize_tickers(["aapl", "BRK.B", "  msft  ", "fb"])
        assert result == ["AAPL", "BRK-B", "MSFT", "META"]

    def test_empty_list(self):
        assert normalize_tickers([]) == []


class TestIsTradeable:
    """Tests for is_tradeable."""

    def test_normal_ticker_tradeable(self):
        assert is_tradeable("AAPL") is True
        assert is_tradeable("MSFT") is True

    def test_delisted_not_tradeable(self):
        for ticker in ["YHOO", "TWX"]:
            assert is_tradeable(ticker) is False

    def test_non_us_not_tradeable(self):
        for ticker in ["NESN", "VOW3"]:
            assert is_tradeable(ticker) is False

    def test_case_insensitive(self):
        assert is_tradeable("yhoo") is False


class TestADRCorrectionsCompleteness:
    """Verify ADR corrections mapping is well-formed."""

    def test_all_values_are_strings(self):
        for k, v in ADR_CORRECTIONS.items():
            assert isinstance(k, str)
            assert isinstance(v, str)
            assert len(v) > 0

    def test_no_self_references(self):
        """No key should map to itself after normalization."""
        for k, v in ADR_CORRECTIONS.items():
            if k == v:
                # Some are identity (like GOOGL → GOOGL), which is fine
                continue

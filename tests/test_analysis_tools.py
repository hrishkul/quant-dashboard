"""
Tests for tools.analysis_tools — conviction tracker, portfolio overlap, clone backtester.

These tests use synthetic DB data. The tools read from the portfolio DB,
so we need to set up test data first.
"""

import pytest
import numpy as np
import pandas as pd

from tools.analysis_tools import (
    _handle_conviction_tracker,
    _handle_portfolio_overlap,
    _handle_clone_backtester,
)
from data.portfolio_db import upsert_fund, upsert_holdings, get_connection


@pytest.fixture(autouse=True)
def setup_test_db():
    """Set up test funds in the DB for analysis tool tests."""
    conn = get_connection()

    # Fund A
    fund_a_id = upsert_fund(
        name="Test Fund A",
        cik="9999901",
        total_value=1_000_000_000,
        num_holdings=5,
        filing_date="2024-01-15",
    )
    upsert_holdings(fund_a_id, [
        {"ticker": "AAPL", "company_name": "Apple Inc", "cusip": "037833100",
         "value": 400_000_000, "shares": 2_600_000, "weight": 0.40},
        {"ticker": "MSFT", "company_name": "Microsoft Corp", "cusip": "594918104",
         "value": 300_000_000, "shares": 800_000, "weight": 0.30},
        {"ticker": "GOOG", "company_name": "Alphabet Inc", "cusip": "02079K305",
         "value": 200_000_000, "shares": 1_500_000, "weight": 0.20},
        {"ticker": "AMZN", "company_name": "Amazon.com Inc", "cusip": "023135106",
         "value": 50_000_000, "shares": 300_000, "weight": 0.05},
        {"ticker": "NVDA", "company_name": "NVIDIA Corp", "cusip": "67066G104",
         "value": 50_000_000, "shares": 100_000, "weight": 0.05},
    ])

    # Fund B — partially overlaps with Fund A
    fund_b_id = upsert_fund(
        name="Test Fund B",
        cik="9999902",
        total_value=500_000_000,
        num_holdings=4,
        filing_date="2024-01-15",
    )
    upsert_holdings(fund_b_id, [
        {"ticker": "AAPL", "company_name": "Apple Inc", "cusip": "037833100",
         "value": 150_000_000, "shares": 1_000_000, "weight": 0.30},
        {"ticker": "MSFT", "company_name": "Microsoft Corp", "cusip": "594918104",
         "value": 100_000_000, "shares": 260_000, "weight": 0.20},
        {"ticker": "TSLA", "company_name": "Tesla Inc", "cusip": "88160R101",
         "value": 150_000_000, "shares": 800_000, "weight": 0.30},
        {"ticker": "META", "company_name": "Meta Platforms", "cusip": "30303M102",
         "value": 100_000_000, "shares": 250_000, "weight": 0.20},
    ])

    yield

    # Cleanup is not strictly needed as tests use a shared DB,
    # but we leave the data for other test classes


class TestConvictionTracker:
    """Tests for conviction tracker tool."""

    def test_single_fund_analysis(self):
        result = _handle_conviction_tracker({"fund_name": "Test Fund A"})
        assert result.success
        assert result.data["fund_name"] == "Test Fund A"
        assert result.data["num_positions"] == 5
        assert "concentration_metrics" in result.data
        assert "hhi" in result.data["concentration_metrics"]

    def test_two_fund_comparison(self):
        result = _handle_conviction_tracker({
            "fund_name": "Test Fund A",
            "compare_fund": "Test Fund B",
        })
        assert result.success
        data = result.data
        assert data["fund_name"] == "Test Fund A"
        assert data["compare_fund"] == "Test Fund B"
        assert "summary" in data
        assert data["summary"]["unique_to_current"] > 0  # GOOG, AMZN, NVDA only in A
        assert data["summary"]["unique_to_compare"] > 0  # TSLA, META only in B

    def test_unknown_fund_fails(self):
        result = _handle_conviction_tracker({"fund_name": "Nonexistent Fund"})
        assert not result.success

    def test_missing_fund_name_fails(self):
        result = _handle_conviction_tracker({})
        assert not result.success

    def test_concentration_metrics_reasonable(self):
        result = _handle_conviction_tracker({"fund_name": "Test Fund A"})
        hhi = result.data["concentration_metrics"]["hhi"]
        # HHI for [0.40, 0.30, 0.20, 0.05, 0.05] = 0.16 + 0.09 + 0.04 + 0.0025 + 0.0025 = 0.295
        assert 0.29 < hhi < 0.31


class TestPortfolioOverlap:
    """Tests for portfolio overlap tool."""

    def test_overlap_computation(self):
        result = _handle_portfolio_overlap({
            "fund_a": "Test Fund A",
            "fund_b": "Test Fund B",
        })
        assert result.success
        data = result.data
        assert data["overlap_metrics"]["shared_positions"] == 2  # AAPL, MSFT

    def test_jaccard_reasonable(self):
        result = _handle_portfolio_overlap({
            "fund_a": "Test Fund A",
            "fund_b": "Test Fund B",
        })
        j = result.data["overlap_metrics"]["jaccard_similarity"]
        # 2 shared out of 7 unique tickers = 2/7 ≈ 0.286
        assert 0.25 < j < 0.35

    def test_weighted_overlap(self):
        result = _handle_portfolio_overlap({
            "fund_a": "Test Fund A",
            "fund_b": "Test Fund B",
        })
        wo = result.data["overlap_metrics"]["weighted_overlap"]
        # min(0.40,0.30) + min(0.30,0.20) = 0.30 + 0.20 = 0.50
        assert abs(wo - 0.50) < 0.01

    def test_missing_fund_fails(self):
        result = _handle_portfolio_overlap({"fund_a": "Test Fund A"})
        assert not result.success

    def test_unknown_fund_fails(self):
        result = _handle_portfolio_overlap({
            "fund_a": "Test Fund A",
            "fund_b": "Nonexistent Fund",
        })
        assert not result.success


class TestCloneBacktester:
    """Tests for clone backtester tool (basic structure only, no live fetching)."""

    def test_missing_fund_name_fails(self):
        result = _handle_clone_backtester({})
        assert not result.success

    def test_unknown_fund_fails(self):
        result = _handle_clone_backtester({"fund_name": "Nonexistent Fund"})
        assert not result.success

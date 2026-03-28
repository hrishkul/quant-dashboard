"""
End-to-end pipeline tests:
  1. SEC EDGAR API → correct data fetched
  2. Parsed holdings → correct structure
  3. DB storage → data integrity
  4. DB tools → correct JSON output for LLM
  5. Tool schemas → valid OpenAI function-calling format
  6. Tool results → properly serialized for LLM consumption

These tests use LIVE SEC EDGAR data (Berkshire Hathaway)
so they require network access.
"""

import json
import pytest

from data.hedge_fund_ingest import (
    ingest_fund,
    list_known_funds,
    _get_latest_13f,
    _get_infotable_xml,
    _parse_13f_xml,
    KNOWN_FUNDS,
)
from data.portfolio_db import (
    get_connection,
    list_funds,
    get_fund_holdings,
    get_fund_top_holdings,
    get_fund_tickers_and_weights,
    search_holdings_by_ticker,
)
from tools.registry import default_registry


# ── Phase 1: SEC EDGAR API Fetch ────────────────────────────────


class TestSECEdgarFetch:
    """Verify SEC EDGAR API returns valid data."""

    def test_known_funds_not_empty(self):
        known = list_known_funds()
        assert len(known) >= 15
        assert "Berkshire Hathaway" in known

    def test_get_latest_13f_returns_filing(self):
        """CIK 1067983 (Berkshire) should have a 13F filing."""
        filing = _get_latest_13f("1067983")
        assert filing is not None
        assert "accession" in filing
        assert "date" in filing
        assert len(filing["accession"]) > 10  # e.g. "0001193125-26-054580"
        assert "-" in filing["accession"]

    def test_get_latest_13f_bad_cik_returns_none(self):
        filing = _get_latest_13f("9999999999")
        assert filing is None

    def test_infotable_xml_download(self):
        """Should download the info table XML for Berkshire's latest 13F."""
        filing = _get_latest_13f("1067983")
        assert filing is not None
        xml = _get_infotable_xml("1067983", filing["accession"])
        assert xml is not None
        assert len(xml) > 1000  # should be substantial XML
        assert "infoTable" in xml  # must contain holdings
        assert "nameOfIssuer" in xml  # must have issuer names
        assert "cusip" in xml  # must have CUSIPs
        assert "value" in xml  # must have values

    def test_parse_xml_returns_holdings(self):
        """Parsed holdings should have correct structure."""
        filing = _get_latest_13f("1067983")
        xml = _get_infotable_xml("1067983", filing["accession"])
        holdings = _parse_13f_xml(xml)

        assert len(holdings) > 10  # Berkshire holds 30+ stocks
        for h in holdings:
            assert "cusip" in h
            assert "company_name" in h
            assert "value" in h
            assert "shares" in h
            assert h["value"] > 0
            assert h["shares"] > 0
            assert len(h["cusip"]) == 9  # CUSIPs are 9 characters

    def test_parse_xml_apple_present(self):
        """Berkshire's largest holding (AAPL) must be in the parsed data."""
        filing = _get_latest_13f("1067983")
        xml = _get_infotable_xml("1067983", filing["accession"])
        holdings = _parse_13f_xml(xml)

        company_names = [h["company_name"].upper() for h in holdings]
        assert any("APPLE" in name for name in company_names)


# ── Phase 2: Full Ingestion + DB Storage ────────────────────────


class TestIngestionPipeline:
    """Test the full ingest_fund flow and DB storage."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Ingest Berkshire once for all tests in this class."""
        result = ingest_fund("Berkshire Hathaway")
        self.result = result
        yield
        # Cleanup: we leave the DB as-is for subsequent tests

    def test_ingest_success(self):
        assert self.result["status"] == "success"
        assert self.result["fund_name"] == "Berkshire Hathaway"

    def test_ingest_has_filing_date(self):
        assert "filing_date" in self.result
        assert len(self.result["filing_date"]) == 10  # YYYY-MM-DD

    def test_ingest_has_total_value(self):
        val = self.result["total_value_usd"]
        assert val > 100_000_000_000  # Berkshire holds > $100B

    def test_ingest_has_holdings_count(self):
        assert self.result["num_holdings"] > 20

    def test_ingest_has_top_5(self):
        top5 = self.result["top_5"]
        assert len(top5) == 5
        for h in top5:
            assert "ticker" in h
            assert "company" in h
            assert "value" in h
            assert "weight" in h

    def test_ingest_unknown_fund(self):
        result = ingest_fund("Nonexistent Fund XYZ")
        assert "error" in result

    def test_ingest_partial_name_match(self):
        result = ingest_fund("berkshire")
        assert result["status"] == "success"


# ── Phase 3: DB Read Operations ─────────────────────────────────


class TestDatabaseReads:
    """Verify DB queries return correct data after ingestion."""

    @pytest.fixture(autouse=True)
    def setup(self):
        ingest_fund("Berkshire Hathaway")

    def test_list_funds_has_berkshire(self):
        funds = list_funds()
        assert len(funds) >= 1
        names = [f["name"] for f in funds]
        assert "Berkshire Hathaway" in names

    def test_fund_metadata_complete(self):
        funds = list_funds()
        brk = next(f for f in funds if f["name"] == "Berkshire Hathaway")
        assert brk["cik"] == "1067983"
        assert brk["total_value"] > 0
        assert brk["num_holdings"] > 0
        assert brk["ingested_at"]  # not empty

    def test_get_fund_holdings_returns_all(self):
        result = get_fund_holdings("Berkshire Hathaway")
        assert "error" not in result
        assert len(result["holdings"]) > 20
        # Each holding has required fields
        for h in result["holdings"]:
            assert "ticker" in h
            assert "company_name" in h
            assert "value" in h
            assert "weight" in h
            assert "shares" in h

    def test_holdings_weights_sum_to_one(self):
        result = get_fund_holdings("Berkshire Hathaway")
        total_weight = sum(h["weight"] for h in result["holdings"])
        assert abs(total_weight - 1.0) < 0.01  # within 1%

    def test_holdings_sorted_by_weight_desc(self):
        result = get_fund_holdings("Berkshire Hathaway")
        weights = [h["weight"] for h in result["holdings"]]
        assert weights == sorted(weights, reverse=True)

    def test_top_n_limits_results(self):
        result = get_fund_top_holdings("Berkshire Hathaway", 3)
        assert len(result["holdings"]) == 3

    def test_get_tickers_and_weights_parallel(self):
        tw = get_fund_tickers_and_weights("Berkshire Hathaway")
        assert "error" not in tw
        assert len(tw["tickers"]) == len(tw["weights"])
        assert len(tw["tickers"]) > 20
        assert abs(sum(tw["weights"]) - 1.0) < 0.01

    def test_tickers_are_strings(self):
        tw = get_fund_tickers_and_weights("Berkshire Hathaway")
        for t in tw["tickers"]:
            assert isinstance(t, str)
            assert len(t) > 0

    def test_search_ticker_finds_apple(self):
        results = search_holdings_by_ticker("AAPL")
        assert len(results) >= 1
        fund_names = [r["fund_name"] for r in results]
        assert "Berkshire Hathaway" in fund_names

    def test_unknown_fund_returns_error(self):
        result = get_fund_holdings("Nonexistent Fund")
        assert "error" in result


# ── Phase 4: Tool Output for LLM ────────────────────────────────


class TestToolOutputForLLM:
    """Verify tool results are properly structured JSON for LLM consumption."""

    @pytest.fixture(autouse=True)
    def setup(self):
        ingest_fund("Berkshire Hathaway")

    def test_list_funds_tool_returns_json(self):
        result = default_registry.invoke("list_available_funds", {})
        assert result.success
        data = result.to_dict()
        # Must be JSON-serializable
        json_str = json.dumps(data, default=str)
        assert len(json_str) > 50

    def test_get_holdings_tool_data_complete(self):
        result = default_registry.invoke("get_fund_holdings", {"fund_name": "Berkshire Hathaway"})
        assert result.success
        assert "holdings" in result.data
        assert "fund_name" in result.data
        assert result.data["fund_name"] == "Berkshire Hathaway"
        # JSON-serializable
        json.dumps(result.to_dict(), default=str)

    def test_get_portfolio_tool_ready_for_analysis(self):
        """get_fund_portfolio output should be directly usable by analysis tools."""
        result = default_registry.invoke("get_fund_portfolio", {"fund_name": "Berkshire Hathaway"})
        assert result.success
        data = result.data
        assert "tickers" in data
        assert "weights" in data
        assert isinstance(data["tickers"], list)
        assert isinstance(data["weights"], list)
        assert len(data["tickers"]) == len(data["weights"])
        # Weights should be valid for downstream tools
        for w in data["weights"]:
            assert isinstance(w, float)
            assert 0 <= w <= 1

    def test_search_tool_returns_structured_data(self):
        result = default_registry.invoke("search_ticker_across_funds", {"ticker": "AAPL"})
        assert result.success
        assert "funds_holding" in result.data
        json.dumps(result.to_dict(), default=str)

    def test_ingest_tool_returns_status(self):
        result = default_registry.invoke("ingest_fund", {"fund_name": "Berkshire Hathaway"})
        assert result.success
        assert result.data["status"] == "success"
        json.dumps(result.to_dict(), default=str)


# ── Phase 5: Tool Schemas for OpenAI Function Calling ────────────


class TestToolSchemasForLLM:
    """Verify all tool schemas are valid for OpenAI function calling."""

    def test_all_tool_schemas_have_required_fields(self):
        schemas = default_registry.list_tools()
        for schema in schemas:
            assert "name" in schema, f"Missing 'name' in schema"
            assert "description" in schema, f"Missing 'description' for {schema.get('name')}"
            assert "parameters" in schema, f"Missing 'parameters' for {schema.get('name')}"
            assert len(schema["description"]) > 10, f"Description too short for {schema['name']}"

    def test_schemas_are_valid_json_schema(self):
        schemas = default_registry.list_tools()
        for schema in schemas:
            params = schema["parameters"]
            assert params.get("type") == "object"
            assert "properties" in params or params == {"type": "object", "properties": {}}

    def test_openai_tool_format_conversion(self):
        """Schemas should convert cleanly to OpenAI function-calling format."""
        from agents.llm_agent import _build_openai_tools
        openai_tools = _build_openai_tools(default_registry)

        assert len(openai_tools) == len(default_registry.tool_names)
        for tool in openai_tools:
            assert tool["type"] == "function"
            assert "function" in tool
            fn = tool["function"]
            assert "name" in fn
            assert "description" in fn
            assert "parameters" in fn
            # Must be JSON-serializable
            json.dumps(tool)

    def test_db_tool_schemas_have_correct_params(self):
        schemas = default_registry.list_tools()
        schema_map = {s["name"]: s for s in schemas}

        # ingest_fund requires fund_name
        ingest = schema_map["ingest_fund"]
        assert "fund_name" in ingest["parameters"]["properties"]
        assert "fund_name" in ingest["parameters"].get("required", [])

        # get_fund_holdings requires fund_name
        holdings = schema_map["get_fund_holdings"]
        assert "fund_name" in holdings["parameters"]["properties"]

        # search_ticker_across_funds requires ticker
        search = schema_map["search_ticker_across_funds"]
        assert "ticker" in search["parameters"]["properties"]

        # list_available_funds has no required params
        list_f = schema_map["list_available_funds"]
        assert list_f["parameters"]["properties"] == {} or "required" not in list_f["parameters"]

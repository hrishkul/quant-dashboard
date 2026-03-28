"""
Portfolio Database — SQLite storage for hedge fund holdings.

Tables:
  - funds: Hedge fund metadata (name, CIK, last updated)
  - holdings: Fund holdings (ticker, shares, value, weight)
  - prices: Cached price snapshots
"""

from __future__ import annotations

import sqlite3
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DB_PATH = Path(".cache/portfolio.db")


def get_connection() -> sqlite3.Connection:
    """Get a SQLite connection, creating the DB and tables if needed."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    _create_tables(conn)
    return conn


def _create_tables(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS funds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            cik TEXT,
            filing_date TEXT,
            total_value REAL DEFAULT 0,
            num_holdings INTEGER DEFAULT 0,
            ingested_at TEXT DEFAULT (datetime('now')),
            metadata TEXT DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS holdings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fund_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            company_name TEXT,
            shares REAL DEFAULT 0,
            value REAL DEFAULT 0,
            weight REAL DEFAULT 0,
            sector TEXT,
            asset_type TEXT DEFAULT 'equity',
            FOREIGN KEY (fund_id) REFERENCES funds(id),
            UNIQUE(fund_id, ticker)
        );

        CREATE INDEX IF NOT EXISTS idx_holdings_fund ON holdings(fund_id);
        CREATE INDEX IF NOT EXISTS idx_holdings_ticker ON holdings(ticker);
    """)


# ── Read Operations (used by LLM tools) ────────────────────────


def list_funds() -> list[dict[str, Any]]:
    """List all ingested hedge funds."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, name, cik, filing_date, total_value, num_holdings, ingested_at FROM funds ORDER BY name"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_fund_holdings(fund_name: str) -> dict[str, Any]:
    """Get all holdings for a fund by name."""
    conn = get_connection()
    fund = conn.execute(
        "SELECT * FROM funds WHERE LOWER(name) = LOWER(?)", (fund_name,)
    ).fetchone()

    if not fund:
        # Try partial match
        fund = conn.execute(
            "SELECT * FROM funds WHERE LOWER(name) LIKE LOWER(?)", (f"%{fund_name}%",)
        ).fetchone()

    if not fund:
        conn.close()
        return {"error": f"Fund '{fund_name}' not found. Use list_funds to see available funds."}

    holdings = conn.execute(
        """SELECT ticker, company_name, shares, value, weight, sector
           FROM holdings WHERE fund_id = ? ORDER BY weight DESC""",
        (fund["id"],),
    ).fetchall()
    conn.close()

    return {
        "fund_name": fund["name"],
        "cik": fund["cik"],
        "filing_date": fund["filing_date"],
        "total_value": fund["total_value"],
        "num_holdings": fund["num_holdings"],
        "holdings": [dict(h) for h in holdings],
    }


def get_fund_top_holdings(fund_name: str, top_n: int = 10) -> dict[str, Any]:
    """Get top N holdings for a fund."""
    result = get_fund_holdings(fund_name)
    if "error" in result:
        return result
    result["holdings"] = result["holdings"][:top_n]
    return result


def search_holdings_by_ticker(ticker: str) -> list[dict[str, Any]]:
    """Find which funds hold a given ticker."""
    conn = get_connection()
    rows = conn.execute(
        """SELECT f.name as fund_name, h.ticker, h.shares, h.value, h.weight
           FROM holdings h JOIN funds f ON h.fund_id = f.id
           WHERE UPPER(h.ticker) = UPPER(?)
           ORDER BY h.value DESC""",
        (ticker,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_fund_tickers_and_weights(fund_name: str) -> dict[str, Any] | None:
    """Get tickers and weights for a fund — ready for tool calls."""
    result = get_fund_holdings(fund_name)
    if "error" in result:
        return result
    holdings = result["holdings"]
    tickers = [h["ticker"] for h in holdings if h["ticker"]]
    weights = [h["weight"] for h in holdings if h["ticker"]]
    # Normalize weights
    total = sum(weights)
    if total > 0:
        weights = [w / total for w in weights]
    return {
        "fund_name": result["fund_name"],
        "tickers": tickers,
        "weights": weights,
    }


# ── Write Operations (used by ingestion only) ──────────────────


def upsert_fund(
    name: str,
    cik: str = "",
    filing_date: str = "",
    total_value: float = 0,
    num_holdings: int = 0,
    metadata: dict | None = None,
) -> int:
    """Insert or update a fund. Returns fund_id."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO funds (name, cik, filing_date, total_value, num_holdings, metadata)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(name) DO UPDATE SET
               cik=excluded.cik,
               filing_date=excluded.filing_date,
               total_value=excluded.total_value,
               num_holdings=excluded.num_holdings,
               metadata=excluded.metadata,
               ingested_at=datetime('now')""",
        (name, cik, filing_date, total_value, num_holdings, json.dumps(metadata or {})),
    )
    row = conn.execute("SELECT id FROM funds WHERE name = ?", (name,)).fetchone()
    conn.commit()
    conn.close()
    return row["id"]


def upsert_holdings(fund_id: int, holdings: list[dict[str, Any]]) -> int:
    """Insert or update holdings for a fund. Returns count."""
    conn = get_connection()
    # Clear existing holdings for this fund
    conn.execute("DELETE FROM holdings WHERE fund_id = ?", (fund_id,))
    for h in holdings:
        conn.execute(
            """INSERT INTO holdings (fund_id, ticker, company_name, shares, value, weight, sector, asset_type)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                fund_id,
                h.get("ticker", ""),
                h.get("company_name", ""),
                h.get("shares", 0),
                h.get("value", 0),
                h.get("weight", 0),
                h.get("sector", ""),
                h.get("asset_type", "equity"),
            ),
        )
    conn.commit()
    conn.close()
    return len(holdings)

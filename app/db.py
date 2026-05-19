"""SQLite access layer for the financial database."""

import sqlite3
from pathlib import Path

from app.config import DB_PATH

# Full schema description provided to the agent LLM so it can write SQL.
DB_SCHEMA = """\
Tables in financials.db:

1. companies
   - ticker TEXT PRIMARY KEY  -- AAPL, MSFT, GOOGL
   - name TEXT                -- Apple Inc., Microsoft Corporation, Alphabet Inc.
   - cik TEXT
   - sic TEXT
   - sector TEXT              -- always 'Technology'
   - fiscal_year_end TEXT     -- September (AAPL), June (MSFT), December (GOOGL)

2. income_statements
   - id INTEGER PRIMARY KEY
   - company_ticker TEXT      -- FK -> companies.ticker
   - fiscal_year INTEGER      -- 2023, 2024, or 2025
   - period_start TEXT        -- e.g. '2024-09-29'
   - period_end TEXT          -- e.g. '2025-09-27'
   - period_type TEXT         -- always 'FY'
   - revenue BIGINT
   - cost_of_revenue BIGINT
   - gross_profit BIGINT      -- NULL for GOOGL
   - research_and_development BIGINT
   - total_operating_expenses BIGINT
   - operating_income BIGINT
   - net_income BIGINT
   - eps_basic REAL
   - eps_diluted REAL

3. balance_sheets
   - id INTEGER PRIMARY KEY
   - company_ticker TEXT
   - fiscal_year INTEGER
   - period_end TEXT
   - period_type TEXT         -- always 'FY'
   - total_assets BIGINT
   - total_liabilities BIGINT
   - stockholders_equity BIGINT
   - cash_and_equivalents BIGINT
   - total_debt BIGINT
   - short_term_debt BIGINT
   - accounts_receivable BIGINT
   - total_current_assets BIGINT
   - total_current_liabilities BIGINT

4. segment_revenue
   - id INTEGER PRIMARY KEY
   - company_ticker TEXT
   - fiscal_year INTEGER
   - period_end TEXT
   - period_type TEXT         -- always 'FY'
   - segment_name TEXT
   - revenue BIGINT
   Segments:
     AAPL  -> iPhone, Mac, iPad, Wearables Home and Accessories, Services
     MSFT  -> Productivity and Business Processes, Intelligent Cloud, More Personal Computing
     GOOGL -> Google Services, Google Cloud, Other Bets, Hedging gains (losses)

5. geographic_revenue
   - id INTEGER PRIMARY KEY
   - company_ticker TEXT
   - fiscal_year INTEGER
   - period_end TEXT
   - period_type TEXT         -- always 'FY'
   - region TEXT
   - revenue BIGINT
   Regions:
     AAPL  -> Americas, Europe, Greater China, Japan, Rest of Asia Pacific
     MSFT  -> United States, Other countries
     GOOGL -> United States, EMEA, APAC, Other Americas, Hedging gains (losses)

NOTES:
- All monetary values are in raw USD (not thousands or millions).
- fiscal_year corresponds to the calendar year of the period_end date.
- GOOGL includes 'Hedging gains (losses)' rows in segment_revenue and geographic_revenue.
"""


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Return a read-only SQLite connection."""
    path = str(db_path or DB_PATH)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def run_query(sql: str, db_path: Path | None = None) -> dict:
    """Execute a read-only SQL query and return results as a dict.

    Returns:
        {"columns": [...], "rows": [{...}, ...]} on success
        {"error": "message"} on failure
    """
    sql_stripped = sql.strip().rstrip(";").strip()
    first_keyword = sql_stripped.split()[0].upper() if sql_stripped else ""
    if first_keyword not in ("SELECT", "WITH"):
        return {"error": f"Only SELECT queries are allowed (got {first_keyword})."}
    if ";" in sql_stripped:
        return {"error": "Multi-statement queries are not allowed."}

    try:
        conn = get_connection(db_path)
        cursor = conn.execute(sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return {"columns": columns, "rows": rows, "row_count": len(rows)}
    except Exception as exc:
        return {"error": str(exc)}


def get_table_info(db_path: Path | None = None) -> dict:
    """Return row counts for every table (useful for sanity checks)."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    tables = [
        r[0]
        for r in cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    ]
    info = {}
    for table in tables:
        count = cursor.execute(f"SELECT COUNT(*) FROM [{table}]").fetchone()[0]
        info[table] = count
    conn.close()
    return info

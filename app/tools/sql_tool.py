"""SQL tool: generates SQL from a question via LLM, then executes it."""

from openai import OpenAI

from app.config import CHAT_MODEL, FIREWORKS_API_KEY, FIREWORKS_BASE_URL
from app.db import DB_SCHEMA, run_query

SQL_GEN_PROMPT = f"""\
You are a SQL expert.  Given a question about financial data, write a single
SQLite SELECT query that answers it.

DATABASE SCHEMA
===============
{DB_SCHEMA}

RULES
=====
- Output ONLY the raw SQL.  No markdown fences, no explanation.
- Use only SELECT statements.
- All monetary values are raw USD (not thousands / millions).
- fiscal_year is the calendar year of period_end (2023, 2024, or 2025).
- AAPL FY ends September, MSFT FY ends June, GOOGL FY ends December.
"""


def _get_client() -> OpenAI:
    return OpenAI(base_url=FIREWORKS_BASE_URL, api_key=FIREWORKS_API_KEY)


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def generate_sql(question: str, client: OpenAI | None = None) -> str:
    """Ask the LLM to write a SQL query for *question*."""
    client = client or _get_client()
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SQL_GEN_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=0.0,
        max_tokens=512,
    )
    sql = resp.choices[0].message.content.strip()
    # Strip markdown fences if the model adds them anyway.
    if sql.startswith("```"):
        sql = sql.split("\n", 1)[1]
    if sql.endswith("```"):
        sql = sql.rsplit("```", 1)[0]
    return sql.strip()


def sql_tool(sql: str) -> str:
    """Execute *sql* against financials.db and return a readable string.

    In Phase 3 the agent LLM will write the SQL itself and pass it here.
    This function can also be used standalone after generate_sql().
    """
    result = run_query(sql)

    if "error" in result:
        return f"SQL ERROR: {result['error']}"

    rows = result["rows"]
    if not rows:
        return "Query returned 0 rows."

    columns = result["columns"]
    lines = [" | ".join(columns)]
    lines.append("-" * len(lines[0]))
    for row in rows:
        lines.append(" | ".join(_fmt(row[c]) for c in columns))

    return "\n".join(lines) + f"\n({result['row_count']} row(s))"


def ask_sql(question: str, client: OpenAI | None = None) -> dict:
    """End-to-end: question -> LLM generates SQL -> execute -> results.

    Returns {"sql": str, "output": str} for inspection.
    """
    sql = generate_sql(question, client=client)
    output = sql_tool(sql)
    return {"sql": sql, "output": output}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _fmt(value) -> str:
    """Format a single cell value for display."""
    if value is None:
        return "NULL"
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int) and abs(value) > 1_000_000:
        return f"{value:,}"
    return str(value)

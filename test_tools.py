"""Quick smoke tests for the SQL and PDF tools.

Usage (requires FIREWORKS_API_KEY in environment):
    python test_tools.py
"""

from app.config import INDEX_DIR
from app.tools.sql_tool import sql_tool, ask_sql
from app.tools.pdf_tool import pdf_tool, init_pdf_tool
from app.vector_store import VectorStore


def test_sql_execute():
    """Test direct SQL execution (no LLM)."""
    print("=" * 60)
    print("TEST: sql_tool — direct execution")
    print("=" * 60)

    print("\n--- Apple FY2025 revenue ---")
    print(sql_tool(
        "SELECT company_ticker, fiscal_year, revenue "
        "FROM income_statements "
        "WHERE company_ticker = 'AAPL' AND fiscal_year = 2025"
    ))

    print("\n--- Read-only guard ---")
    print(sql_tool("DELETE FROM companies WHERE ticker = 'AAPL'"))


def test_sql_generation():
    """Test LLM-based SQL generation + execution."""
    print("\n" + "=" * 60)
    print("TEST: ask_sql — LLM generates SQL from question")
    print("=" * 60)

    questions = [
        "What was Apple's total net revenue in fiscal year 2025?",
        "Which company had the highest current ratio in their most recent fiscal year?",
        "What percentage of Microsoft's total revenue came from the United States in fiscal year 2025?",
    ]

    for q in questions:
        print(f"\n--- Q: {q} ---")
        result = ask_sql(q)
        print(f"  Generated SQL: {result['sql']}")
        print(f"  Result:\n{result['output']}")


def test_pdf_tool():
    """Test PDF vector search."""
    print("\n" + "=" * 60)
    print("TEST: pdf_tool — vector search")
    print("=" * 60)

    store = VectorStore()
    store.load(INDEX_DIR)
    init_pdf_tool(store)

    print("\n--- Apple supply chain risks (FY2025 10-K) ---")
    result = pdf_tool(
        "supply chain risk factors",
        ticker="AAPL",
        fiscal_year="FY2025",
        top_k=3,
    )
    for section in result.split("\n\n---\n\n"):
        lines = section.split("\n", 1)
        header = lines[0]
        body = lines[1][:150] + "..." if len(lines) > 1 else ""
        print(f"  {header}")
        print(f"    {body}\n")

    print("--- Microsoft segment definitions (FY2025 10-K) ---")
    result = pdf_tool(
        "segment reporting definitions Productivity Intelligent Cloud Personal Computing",
        ticker="MSFT",
        fiscal_year="FY2025",
        top_k=3,
    )
    for section in result.split("\n\n---\n\n"):
        lines = section.split("\n", 1)
        header = lines[0]
        body = lines[1][:150] + "..." if len(lines) > 1 else ""
        print(f"  {header}")
        print(f"    {body}\n")

    print("--- YouTube advertising revenue (all filings) ---")
    result = pdf_tool("YouTube advertising revenue growth", top_k=3)
    for section in result.split("\n\n---\n\n"):
        lines = section.split("\n", 1)
        header = lines[0]
        print(f"  {header}")


if __name__ == "__main__":
    test_sql_execute()
    test_sql_generation()
    test_pdf_tool()
    print("\n\nAll tests passed.")

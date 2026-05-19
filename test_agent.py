"""Test the agent with SQL-only, PDF-only, and multi-step questions.

Usage (requires FIREWORKS_API_KEY in .env or environment):
    python test_agent.py
"""

from app.agent import Agent
from app.config import INDEX_DIR
from app.tools.pdf_tool import init_pdf_tool
from app.vector_store import VectorStore


def main():
    # Load vector index
    print("Loading PDF index ...")
    store = VectorStore()
    store.load(INDEX_DIR)
    init_pdf_tool(store)

    agent = Agent()

    test_cases = [
        {
            "label": "SQL-only (Tier 1)",
            "question": "What was Apple's total net revenue in fiscal year 2025?",
            "expected": "$416.2 billion",
        },
        {
            "label": "PDF-only (Tier 1)",
            "question": (
                "What were the primary risk factors Apple disclosed "
                "related to its supply chain in its fiscal year 2025 "
                "10-K filing?"
            ),
            "expected": "supply chain disruptions, single-source components, etc.",
        },
        {
            "label": "SQL + PDF multi-step (Tier 2)",
            "question": (
                "How did Apple's Greater China revenue change between "
                "fiscal year 2024 and fiscal year 2025, and does the "
                "10-K filing explain why?"
            ),
            "expected": (
                "~$66.95B -> ~$64.38B (-3.8%), "
                "due to lower iPhone sales offset by Mac"
            ),
        },
    ]

    for tc in test_cases:
        print(f"\n{'=' * 60}")
        print(f"TEST: {tc['label']}")
        print(f"Q: {tc['question']}")
        print(f"Expected: {tc['expected']}")
        print("=" * 60)

        result = agent.answer(tc["question"])

        print(f"\nAgent answer:\n{result['answer']}")
        print(f"\nTools used ({len(result['evidence'])} calls):")
        for ev in result["evidence"]:
            if ev["tool"] == "sql":
                print(f"  - SQL: {ev['sql'][:100]}...")
            elif ev["tool"] == "pdf":
                filters = ""
                if ev.get("ticker"):
                    filters += f" ticker={ev['ticker']}"
                if ev.get("fiscal_year"):
                    filters += f" fy={ev['fiscal_year']}"
                print(f"  - PDF search: \"{ev['query']}\"{filters}")

    print("\n\nAll agent tests complete.")


if __name__ == "__main__":
    main()

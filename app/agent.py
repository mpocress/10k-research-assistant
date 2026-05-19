"""Agentic loop: routes questions to SQL and PDF tools via function calling."""

from __future__ import annotations

import json
import re
import time

from openai import APIStatusError, OpenAI, RateLimitError

from app.config import CHAT_MODEL, FIREWORKS_API_KEY, FIREWORKS_BASE_URL, MAX_AGENT_STEPS
from app.db import DB_SCHEMA
from app.tools.pdf_tool import pdf_tool
from app.tools.sql_tool import sql_tool

# ------------------------------------------------------------------
# System prompt
# ------------------------------------------------------------------

SYSTEM_PROMPT = f"""\
You are a financial research assistant that answers questions about
Apple (AAPL), Microsoft (MSFT), and Alphabet (GOOGL) using their
structured financial data and 10-K SEC filings (FY2024 and FY2025).

TOOL USAGE GUIDELINES
=====================
- Use **query_database** for numeric / quantitative questions:
  revenue, income, balance-sheet items, segment breakdowns,
  geographic revenue, ratios, growth rates, comparisons.
- Use **search_filings** for qualitative / narrative questions:
  risk factors, strategy, management discussion, segment definitions,
  explanations of financial changes.
- For questions that need BOTH data and context, call both tools
  (possibly multiple times).
- You may call tools more than once to refine or gather more evidence.
- If a SQL query errors, read the error and fix the query.

ANSWERING GUIDELINES
====================
- Ground every claim in tool results.  Do not guess.
- Be precise with numbers (include dollar amounts and percentages).
- When citing filing passages, mention the company, year, and page.
- Give a direct answer first, then supporting detail.

FISCAL YEAR NOTES (CRITICAL)
============================
Each company has a DIFFERENT fiscal year end:
- Apple:     FY ends in September.  fiscal_year 2025 = period ending 2025-09-27, fiscal_year 2024 = period ending 2024-09-28
- Microsoft: FY ends in June.      fiscal_year 2025 = period ending 2025-06-30, fiscal_year 2024 = period ending 2024-06-30
- Alphabet:  FY ends in December.  fiscal_year 2025 = period ending 2025-12-31, fiscal_year 2024 = period ending 2024-12-31

The database has fiscal_year values 2023, 2024, and 2025 for ALL companies.

When comparing across companies (e.g. "which company grew fastest"):
- Each company's "two most recent fiscal years" are fiscal_year=2024 and fiscal_year=2025.
- To compute revenue growth, get EACH company's revenue for fiscal_year=2024 and fiscal_year=2025 from income_statements, then calculate (fy2025 - fy2024) / fy2024 * 100.
- Do NOT use MAX(fiscal_year) globally — use each company's own most recent two years.

For segment_revenue, the "two most recent fiscal years" are ALSO fiscal_year=2024 and fiscal_year=2025.
For the "last two years" of growth, compute FY2023->FY2024 and FY2024->FY2025 separately.

IMPORTANT: Always respond with a natural language answer. Never output raw JSON or tool calls as your final answer.

SQL EXAMPLES FOR COMMON PATTERNS
=================================
-- Revenue growth for each company between their two most recent FYs:
SELECT curr.company_ticker,
       prev.fiscal_year AS prev_fy, prev.revenue AS prev_rev,
       curr.fiscal_year AS curr_fy, curr.revenue AS curr_rev,
       ROUND((curr.revenue - prev.revenue) * 100.0 / prev.revenue, 1) AS growth_pct
FROM income_statements curr
JOIN income_statements prev
  ON curr.company_ticker = prev.company_ticker
 AND curr.fiscal_year = prev.fiscal_year + 1
WHERE curr.fiscal_year = (
    SELECT MAX(fiscal_year) FROM income_statements i2
    WHERE i2.company_ticker = curr.company_ticker
)
ORDER BY growth_pct DESC;

-- Absolute revenue increase per company:
SELECT curr.company_ticker,
       curr.revenue - prev.revenue AS revenue_increase
FROM income_statements curr
JOIN income_statements prev
  ON curr.company_ticker = prev.company_ticker
 AND curr.fiscal_year = prev.fiscal_year + 1
WHERE curr.fiscal_year = (
    SELECT MAX(fiscal_year) FROM income_statements i2
    WHERE i2.company_ticker = curr.company_ticker
)
ORDER BY revenue_increase DESC;

-- Segment revenue for a company across multiple years:
SELECT fiscal_year, segment_name, revenue
FROM segment_revenue
WHERE company_ticker = 'AAPL'
  AND fiscal_year IN (2023, 2024, 2025)
ORDER BY fiscal_year, segment_name;

-- Segment breakdown of revenue increase for the company with largest absolute increase:
-- Step 1: First query absolute revenue increase per company (see above)
-- Step 2: Then query segment_revenue for the winning company:
SELECT fiscal_year, segment_name, revenue
FROM segment_revenue
WHERE company_ticker = 'GOOGL'
  AND fiscal_year IN (2024, 2025)
ORDER BY segment_name, fiscal_year;
-- Calculate increase per segment: FY2025 revenue - FY2024 revenue for each segment_name.

-- Growth rates across TWO consecutive year-pairs for specific segments:
-- When asked for "last two years" of growth, compute BOTH FY2023->FY2024 AND FY2024->FY2025:
SELECT fiscal_year, segment_name, revenue
FROM segment_revenue
WHERE company_ticker = 'AAPL'
  AND segment_name IN ('Services', 'iPhone')
  AND fiscal_year IN (2023, 2024, 2025)
ORDER BY segment_name, fiscal_year;
-- Then calculate: growth_yr1 = (fy2024 - fy2023)/fy2023 * 100, growth_yr2 = (fy2025 - fy2024)/fy2024 * 100

MULTI-STEP STRATEGY (CRITICAL)
===============================
For complex questions requiring multiple data points, you MUST make MULTIPLE tool calls:
1. Make your FIRST tool call to get the primary data.
2. Analyze the results, then make ADDITIONAL tool calls for further details.
3. NEVER give a final answer if you haven't gathered ALL the data the question asks for.
4. For segment breakdowns: first find the winner, then ALWAYS query segment_revenue for that company in a SECOND call.
5. For "last two years" of growth: query ALL THREE fiscal years (2023, 2024, 2025) in one query, then compute both growth rates.
6. If a question asks to "break down" something, you MUST query the breakdown data before answering.

DATABASE SCHEMA
===============
{DB_SCHEMA}
"""

# ------------------------------------------------------------------
# Tool definitions (OpenAI function-calling format)
# ------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": (
                "Execute a read-only SQL query against the financial SQLite "
                "database.  Use this for any numeric or structured data: "
                "revenue, income, balance sheets, segments, geographic "
                "breakdowns, ratios, growth calculations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "A SQLite SELECT query.",
                    }
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_filings",
            "description": (
                "Search the 10-K SEC filings for narrative information.  "
                "Returns relevant passages with source citations.  Use this "
                "for risk factors, strategy, segment definitions, management "
                "discussion, or qualitative explanations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language search query.",
                    },
                    "ticker": {
                        "type": "string",
                        "description": "Filter by company: AAPL, MSFT, or GOOGL.",
                        "enum": ["AAPL", "MSFT", "GOOGL"],
                    },
                    "fiscal_year": {
                        "type": "string",
                        "description": "Filter by filing year: FY2024 or FY2025.",
                        "enum": ["FY2024", "FY2025"],
                    },
                },
                "required": ["query"],
            },
        },
    },
]

TOOL_NAMES = {t["function"]["name"] for t in TOOLS}

# ------------------------------------------------------------------
# Helpers to parse tool calls that the model emits as plain text
# ------------------------------------------------------------------

def _parse_text_tool_calls(text: str) -> list[dict] | None:
    """Try to extract tool calls when the model writes them as JSON text
    instead of using the structured function-calling mechanism.

    Returns a list of {"name": str, "arguments": dict} or None.
    """
    if not text:
        return None

    calls: list[dict] = []

    # Strip leading tokens like <|python_tag|>
    cleaned = re.sub(r"<\|[^|]+\|>", "", text).strip()

    # Try parsing as a JSON array of tool-call objects (or JSON strings)
    try:
        arr = json.loads(cleaned)
        if isinstance(arr, list):
            for item in arr:
                obj = json.loads(item) if isinstance(item, str) else item
                if isinstance(obj, dict):
                    name = obj.get("name", "")
                    if name in TOOL_NAMES:
                        args = obj.get("parameters") or obj.get("arguments") or {}
                        calls.append({"name": name, "arguments": args})
            if calls:
                return calls
    except (json.JSONDecodeError, TypeError):
        pass

    # Try parsing as a single JSON object
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            name = obj.get("name", "")
            if name in TOOL_NAMES:
                args = obj.get("parameters") or obj.get("arguments") or {}
                calls.append({"name": name, "arguments": args})
                return calls
    except (json.JSONDecodeError, TypeError):
        pass

    # Fallback: find JSON objects with known tool names embedded in text
    for match in re.finditer(r'\{[^{}]*"name"\s*:\s*"(\w+)"[^{}]*\}', text):
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        name = obj.get("name", "")
        if name not in TOOL_NAMES:
            continue
        args = obj.get("parameters") or obj.get("arguments") or {}
        calls.append({"name": name, "arguments": args})

    return calls if calls else None


# ------------------------------------------------------------------
# Agent
# ------------------------------------------------------------------


class Agent:
    def __init__(self) -> None:
        self.client = OpenAI(
            base_url=FIREWORKS_BASE_URL,
            api_key=FIREWORKS_API_KEY,
        )

    # -- LLM call with retry -------------------------------------------

    def _chat(self, **kwargs):
        """Call chat completions with retry on rate-limit errors."""
        for attempt in range(5):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                if isinstance(exc, RateLimitError) or (
                    isinstance(exc, APIStatusError) and exc.status_code == 429
                ):
                    wait = 2 ** attempt
                    print(f"  Rate limited, retrying in {wait}s ...")
                    time.sleep(wait)
                    continue
                raise
        return self.client.chat.completions.create(**kwargs)

    # -- public API -----------------------------------------------------

    def answer(self, question: str) -> dict:
        """Run the agent loop and return {"answer": str, "evidence": list}."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        evidence: list[dict] = []

        for step in range(MAX_AGENT_STEPS):
            resp = self._chat(
                model=CHAT_MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=4096,
            )

            msg = resp.choices[0].message

            # --- Path A: proper structured tool calls from the API ---
            if msg.tool_calls:
                assistant_dict: dict = {"role": "assistant", "content": msg.content or ""}
                assistant_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
                messages.append(assistant_dict)

                for tc in msg.tool_calls:
                    args = json.loads(tc.function.arguments)
                    result, ev = self._dispatch(tc.function.name, args)
                    evidence.append(ev)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                continue

            # --- Path B: model wrote tool calls as plain text ---
            if msg.content:
                parsed = _parse_text_tool_calls(msg.content)
                if parsed:
                    # Execute the tools, then feed results back as a
                    # user message (avoids malformed tool-role issues).
                    results_parts: list[str] = []
                    for p in parsed:
                        result, ev = self._dispatch(p["name"], p["arguments"])
                        evidence.append(ev)
                        results_parts.append(
                            f"Tool: {p['name']}\nResult:\n{result}"
                        )
                    messages.append({"role": "assistant", "content": msg.content})
                    messages.append({
                        "role": "user",
                        "content": (
                            "Here are the tool results:\n\n"
                            + "\n\n---\n\n".join(results_parts)
                            + "\n\nNow provide your final answer in natural language."
                        ),
                    })
                    continue

            # --- Path C: no tool calls — final answer ---
            # Check if the answer is complete for multi-part questions
            nudge = self._completeness_check(question, msg.content or "", evidence, step)
            if nudge:
                messages.append({"role": "assistant", "content": msg.content or ""})
                messages.append({"role": "user", "content": nudge})
                continue
            return {"answer": msg.content or "", "evidence": evidence}

        # Exhausted steps — ask for a final answer.
        messages.append({
            "role": "user",
            "content": "Summarise your findings into a final answer now.",
        })
        resp = self._chat(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=4096,
        )
        return {
            "answer": resp.choices[0].message.content or "",
            "evidence": evidence,
        }

    # -- completeness check ---------------------------------------------

    def _completeness_check(self, question: str, answer: str, evidence: list, step: int) -> str | None:
        """Return a nudge message if the answer seems incomplete, else None.
        Only nudge once (on early steps) to avoid infinite loops."""
        if step > 3:
            return None  # Don't nudge after several steps

        q_lower = question.lower()

        # If question asks for segment breakdown but answer doesn't mention segments
        if ("segment" in q_lower or "break down" in q_lower or "breakdown" in q_lower):
            has_segment_data = any(
                ev.get("tool") == "sql" and "segment" in ev.get("sql", "").lower()
                for ev in evidence
            )
            if not has_segment_data:
                return (
                    "You haven't queried the segment_revenue table yet. "
                    "The question asks to break down the increase by business segment. "
                    "Please query segment_revenue for the winning company's segments "
                    "in fiscal_year 2024 and 2025, then provide the full answer with segment breakdown."
                )

        # If question asks for "last two years" of growth but answer only has one growth rate
        if "each of the last two years" in q_lower or "for each of the last two" in q_lower:
            has_three_years = any(
                ev.get("tool") == "sql" and "2023" in ev.get("sql", "")
                for ev in evidence
            )
            if not has_three_years:
                return (
                    "You need data for fiscal years 2023, 2024, and 2025 to compute "
                    "growth rates for each of the last two years. Please query "
                    "segment_revenue with fiscal_year IN (2023, 2024, 2025)."
                )

        return None

    # -- tool dispatch --------------------------------------------------

    def _dispatch(self, name: str, args: dict) -> tuple[str, dict]:
        """Call the right tool and return (result_text, evidence_dict)."""
        if name == "query_database":
            result = sql_tool(args["sql"])
            ev = {"tool": "sql", "sql": args["sql"], "result": result}
            return result, ev

        if name == "search_filings":
            result = pdf_tool(
                query=args["query"],
                ticker=args.get("ticker"),
                fiscal_year=args.get("fiscal_year"),
            )
            ev = {
                "tool": "pdf",
                "query": args["query"],
                "ticker": args.get("ticker"),
                "fiscal_year": args.get("fiscal_year"),
                "result": result,
            }
            return result, ev

        return f"Unknown tool: {name}", {"tool": name, "error": "unknown"}

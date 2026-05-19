"""Run all dev questions through the agent, save answers, and compare to gold.

Usage (requires FIREWORKS_API_KEY in .env or environment):
    python evaluate.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from app.agent import Agent
from app.config import INDEX_DIR
from app.tools.pdf_tool import init_pdf_tool
from app.vector_store import VectorStore

DEV_QUESTIONS = Path("questions/dev_questions.json")
DEV_GOLD = Path("questions/dev_questions_with_answers.json")
OUTPUT = Path("questions/dev_answers.json")


def main() -> None:
    # Load index
    print("Loading PDF index ...")
    store = VectorStore()
    store.load(INDEX_DIR)
    init_pdf_tool(store)

    agent = Agent()

    # Load questions
    with open(DEV_QUESTIONS) as f:
        questions = json.load(f)
    with open(DEV_GOLD) as f:
        gold = {q["id"]: q for q in json.load(f)}

    answers: dict[str, str] = {}
    results: list[dict] = []

    for q in questions:
        qid = q["id"]
        print(f"\n{'=' * 60}")
        print(f"[{qid}] (tier {q['tier']}, {q['required_modalities']})")
        print(f"Q: {q['question']}")

        start = time.time()
        result = agent.answer(q["question"])
        elapsed = time.time() - start

        answer = result["answer"]
        answers[qid] = answer
        tools_used = [ev["tool"] for ev in result["evidence"]]

        print(f"A: {answer[:300]}{'...' if len(answer) > 300 else ''}")
        print(f"Tools: {tools_used}  ({elapsed:.1f}s)")

        if qid in gold:
            g = gold[qid]
            print(f"Gold: {g['gold_answer'][:200]}{'...' if len(g['gold_answer']) > 200 else ''}")

        results.append({
            "id": qid,
            "tier": q["tier"],
            "modalities": q["required_modalities"],
            "tools_used": tools_used,
            "elapsed": round(elapsed, 1),
        })

        # Brief pause to respect rate limits
        time.sleep(2)

    # Save dev_answers.json
    with open(OUTPUT, "w") as f:
        json.dump(answers, f, indent=2)
    print(f"\n\nSaved {len(answers)} answers to {OUTPUT}")

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for r in results:
        print(f"  {r['id']} | tier {r['tier']} | tools: {r['tools_used']} | {r['elapsed']}s")


if __name__ == "__main__":
    main()

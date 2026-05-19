"""FastAPI server — entry point for the 10-K Research Assistant."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from app.agent import Agent
from app.config import DB_PATH, INDEX_DIR, PDF_DIR
from app.db import get_table_info
from app.tools.pdf_tool import init_pdf_tool
from app.vector_store import VectorStore

STATIC_DIR = Path(__file__).parent / "static"

agent: Agent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    print("Loading PDF vector index ...")
    store = VectorStore()
    store.load(INDEX_DIR)
    init_pdf_tool(store)
    agent = Agent()
    print("Agent ready.")
    yield


app = FastAPI(title="10-K Research Assistant", lifespan=lifespan)


# ------------------------------------------------------------------
# Health / diagnostics
# ------------------------------------------------------------------

@app.get("/health")
async def health():
    """Quick readiness check: confirms DB and PDFs are present."""
    db_ok = DB_PATH.exists()
    pdf_count = len(list(PDF_DIR.glob("*.pdf"))) if PDF_DIR.exists() else 0
    table_info = get_table_info() if db_ok else {}

    return {
        "status": "ok" if db_ok and pdf_count == 6 else "degraded",
        "database": str(DB_PATH),
        "database_exists": db_ok,
        "table_row_counts": table_info,
        "pdf_count": pdf_count,
        "agent_ready": agent is not None,
    }


# ------------------------------------------------------------------
# Chat endpoint
# ------------------------------------------------------------------

@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    question = body.get("question", "")
    if not question:
        return JSONResponse({"error": "No question provided"}, status_code=400)

    if agent is None:
        return JSONResponse({"error": "Agent not initialised"}, status_code=503)

    try:
        result = agent.answer(question)
    except Exception as exc:
        logging.exception("Agent error for question: %s", question)
        return JSONResponse({"error": "An error occurred while processing your question."}, status_code=500)

    return JSONResponse({
        "answer": result["answer"],
        "evidence": result["evidence"],
    })


# ------------------------------------------------------------------
# UI (placeholder served from static/)
# ------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return HTMLResponse(content=index.read_text())
    return HTMLResponse("<h3>UI coming in Phase 4</h3>")

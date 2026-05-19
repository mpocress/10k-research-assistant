# 10-K Research Assistant

A local agentic RAG system that answers financial questions about Apple, Microsoft, and Alphabet by routing between a SQLite database and 10-K PDF filings.

## Requirements

- Python 3.11+
- `uv`
- A Fireworks AI API key

## Setup

```bash
# 1. Prepare the local environment and data
./setup.sh

# 2. Activate the virtual environment created by setup.sh
#    Linux/Mac or Windows Git Bash/WSL:
source .venv/bin/activate
#    Windows PowerShell:
.venv\Scripts\Activate.ps1

# 3. Set your Fireworks API key
#    Linux/Mac or Windows Git Bash/WSL:
export FIREWORKS_API_KEY="your_key_here"
#    Windows PowerShell:
$env:FIREWORKS_API_KEY="your_key_here"

# 4. Build the PDF vector index (one-time, ~2 minutes)
#    Skip this step if you cloned the repo — the pre-built index is already in data/vector_index/
python build_index.py

# 5. Start the server
python run.py
```

The server starts at **http://localhost:8000**. To expose it on all interfaces (e.g., Docker or a remote VM), edit `run.py` and change `host="127.0.0.1"` to `host="0.0.0.0"`.

`setup.sh` installs the Python dependencies required by the app, prepares `data/financials.db`, and ensures the six filing PDFs exist under `data/pdfs/`. It requires a bash-compatible shell (Linux, Mac, WSL, or Git Bash). On native Windows PowerShell, use the manual setup path instead.

If you prefer a manual setup instead of `setup.sh`, install `requirements.txt`, ensure the data files are present under `data/`, then continue with the same environment variable, indexing, and run steps above.

## Usage

### Browser UI

Open http://localhost:8000 in your browser. Type a question or click a sample question.

### HTTP API

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What was Apple total net revenue in fiscal year 2025?"}'
```

Returns:
```json
{
  "answer": "Apple's total net revenue in fiscal year 2025 was $416,161,000,000.",
  "evidence": [
    {"tool": "sql", "sql": "SELECT ...", "result": "..."},
    {"tool": "pdf", "query": "...", "ticker": "AAPL", "fiscal_year": "FY2025", "result": "[1] AAPL FY2025 ..."}
  ]
}
```

### Health Check

```bash
curl http://localhost:8000/health
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `FIREWORKS_API_KEY` | Yes | — | Your Fireworks AI API key |
| `CHAT_MODEL` | No | `accounts/fireworks/models/llama-v3p3-70b-instruct` | LLM for agent reasoning |
| `EMBED_MODEL` | No | `nomic-ai/nomic-embed-text-v1.5` | Embedding model for PDF search |

## Project Structure

```
app/
  main.py           FastAPI server (API + UI)
  agent.py          Agent loop with function-calling
  config.py         Configuration and constants
  db.py             SQLite access layer
  pdf_index.py      PDF text extraction and chunking
  vector_store.py   In-memory vector store (numpy)
  tools/
    sql_tool.py     SQL generation and execution
    pdf_tool.py     PDF retrieval via vector search
  static/
    index.html      Chat UI
data/
  financials.db     SQLite database
  pdfs/             Six 10-K filings (AAPL, MSFT, GOOGL)
  vector_index/     Pre-built embeddings (created by build_index.py)
questions/          Dev questions, gold answers, and eval output
build_index.py      One-time script to build PDF vector index
run.py              Entry point
evaluate.py         Run dev questions and save answers to questions/dev_answers.json
report.md           Technical report
```

## Evaluation

```bash
python evaluate.py
```

Runs all 10 dev questions through the agent and saves results to `questions/dev_answers.json`.

## Limitations

- **Local only:** this server is intended for local development. It has no authentication and should not be exposed to the internet.
- **Data scope:** covers only Apple, Microsoft, and Alphabet for FY2024 and FY2025.
- **PDF extraction:** 10-K financial tables sometimes extract poorly under plain PyMuPDF text extraction. Numerical data is best queried via the SQL tool rather than PDF search.
- **LLM variability:** at low temperature the agent occasionally produces incorrect fiscal year labels or skips tool calls on complex multi-part questions.
- **Not investment advice:** this tool is for research and educational purposes only.

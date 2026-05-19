# Data Directory

This directory holds the local data used by the 10-K Research Assistant.

Expected contents after setup:

- `financials.db`: SQLite database with structured financial data (income statements, balance sheets, segment revenue, geographic revenue) for AAPL, MSFT, and GOOGL across FY2023–FY2025
- `pdfs/`: six 10-K filings (AAPL, MSFT, GOOGL × FY2024/FY2025)
- `vector_index/`: pre-built PDF embeddings (`embeddings.npy` + `chunks.json`), created by `build_index.py`
- `manifest.json`: inventory of key data assets

If `financials.db` or the PDFs are missing, run `./setup.sh` from the project root to fetch and build them. `setup.sh` will reuse existing valid assets and only download raw SEC inputs when needed.

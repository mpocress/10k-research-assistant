import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "financials.db"
PDF_DIR = BASE_DIR / "data" / "pdfs"
INDEX_DIR = BASE_DIR / "data" / "vector_index"

# Fireworks API
FIREWORKS_API_KEY = os.getenv("FIREWORKS_API_KEY")
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"

# Models
CHAT_MODEL = os.getenv(
    "CHAT_MODEL", "accounts/fireworks/models/llama-v3p3-70b-instruct"
)
EMBED_MODEL = os.getenv(
    "EMBED_MODEL", "nomic-ai/nomic-embed-text-v1.5"
)

# Agent
MAX_AGENT_STEPS = 10
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K_CHUNKS = 8

"""Settings. Every value can be overridden with an environment variable (DUCKTALK_*)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"DUCKTALK_{name}", default)


# --- model server (llama.cpp llama-server) ---
LLAMA_HOST = _env("LLAMA_HOST", "127.0.0.1")
LLAMA_PORT = int(_env("LLAMA_PORT", "8080"))
LLAMA_URL = _env("LLAMA_URL", f"http://{LLAMA_HOST}:{LLAMA_PORT}")
LLAMA_SERVER_EXE = _env("LLAMA_SERVER", "")                      # empty = search PATH and common folders
CONTEXT_TOKENS = int(_env("CONTEXT", "4096"))
MAX_NEW_TOKENS = int(_env("MAX_NEW_TOKENS", "300"))
MODEL_TIMEOUT_S = int(_env("MODEL_TIMEOUT", "900"))

# --- model file (downloaded once from Hugging Face, then fully offline) ---
MODEL_REPO = _env("MODEL_REPO", "techietech22/ducktalk-qwen3-4b-GGUF")
MODEL_FILE = _env("MODEL_FILE", "ducktalk-qwen3-4b-Q6_K.gguf")
MODEL_SIZE_BYTES = 3_306_261_440                                    # integrity check for the default file
MODEL_DIR = Path(_env("MODEL_DIR", str(Path.home() / ".ducktalk" / "models")))

# --- web app ---
APP_HOST = "127.0.0.1"                                              # never 0.0.0.0: local-only by design
APP_PORT = int(_env("PORT", "8000"))

# --- limits ---
DEMO_DIR = ROOT / "demo_data"
MAX_UPLOAD_MB = int(_env("MAX_UPLOAD_MB", "50"))
MAX_TABLES = int(_env("MAX_TABLES", "12"))
QUERY_TIMEOUT_S = int(_env("QUERY_TIMEOUT", "15"))
MAX_RESULT_ROWS = int(_env("MAX_RESULT_ROWS", "1000"))
DUCKDB_MEMORY_LIMIT = _env("DUCKDB_MEMORY", "2GB")                    # a runaway query fails instead of freezing the laptop
MAX_ATTEMPTS = 1 + int(_env("MAX_FIXES", "2"))                       # first try + self-correction retries

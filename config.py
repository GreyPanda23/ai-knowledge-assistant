"""Central settings. Change values here instead of hunting through the code."""

import os
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).parent
ENV_FILE = BASE_DIR / ".env"   # API keys and personal settings; git-ignored


def _setting(name: str) -> str:
    """A personal setting from the environment or .env (Streamlit Cloud's Secrets end up in the environment)."""
    return (os.environ.get(name) or dotenv_values(ENV_FILE).get(name) or "").strip()


# --- Where the app keeps documents ---
# Saved library: one library on disk, kept between visits. Right on your own computer, where you're the only user.
# Private libraries (the default): each visitor of the app gets their own, in memory, and nobody else can see it.
# That's what a hosted app needs: with one shared library, every visitor could read everyone's uploads.
# Private is the default so a new deployment is safe without extra settings; your .env turns the saved one on.
SAVED_LIBRARY = _setting("SAVED_LIBRARY").lower() in {"1", "true", "yes"}
PRIVATE_IDLE_MINUTES = 60      # a private library unused this long is deleted (visitors who left free their memory)

# The companion app: spreadsheet calculations are sent there, because it computes them from every row.
DATA_ANALYST_URL = "https://ai-data-analyst-b5xopjcjsmtqpydyrdtdes.streamlit.app/"

# --- LLM ---
# Each choice is (backend, model id). The app's sidebar lets you switch between them;
# DEFAULT_MODEL is used by the command-line tools and when the app starts.
# The backend is "ollama" (this computer) or a cloud service from PROVIDERS below.
# Free models change often: https://openrouter.ai/models?max_price=0 and https://console.groq.com/docs/models
# Measured on the sample documents (Dec 2026): GLM 5.3 6/6 eval, 11/12 harder set, ~2-3 s per answer;
# Nemotron 6/6, ~4-9 s; Gemma was rate-limited upstream (shared free pool) when tested.
# The order matters: when the chosen model is busy, the other cloud models are tried in this order. Groq is last:
# its free plan allows only 100 requests a day, and in the data analyst it was less accurate than GLM.
MODEL_CHOICES = {
    "GLM 5.3 · OpenRouter (free)": ("openrouter", "z-ai/glm-5.3:free"),
    "Gemma 4 31B · OpenRouter (free)": ("openrouter", "google/gemma-4-31b-it:free"),
    "Nemotron 3 Ultra · OpenRouter (free)": ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free"),
    "GPT-OSS 120B · Groq (free)": ("groq", "openai/gpt-oss-120b"),
    "Llama 3.2 3B · local (offline, private)": ("ollama", "llama3.2:3b"),
}
DEFAULT_MODEL = "GLM 5.3 · OpenRouter (free)"
SWITCH_WHEN_BUSY = True          # try the other cloud models when the chosen one is busy
BUSY_PAUSE = 120                 # seconds before a busy model is tried first again
LLM_TEMPERATURE = 0.1            # low = stick closely to the documents

# Ollama (local): runs on this Mac, nothing leaves it.
OLLAMA_HOST = "http://localhost:11434"
LLM_CONTEXT_TOKENS = 8192        # how much text the local model can see at once

# Free cloud services with an OpenAI-style API. Each has its own free key, in .env (git-ignored) or the app's Secrets
# on Streamlit Cloud, and its own limits. Excerpts you ask about are sent to the service and the model's maker.
# "check" is a page that answers 401 for a wrong key. No credit card on either account means nothing can be charged.
PROVIDERS = {
    "openrouter": {"name": "OpenRouter", "url": "https://openrouter.ai/api/v1", "check": "/key",
                   "key": "OPENROUTER_API_KEY", "example": "sk-or-...", "signup": "https://openrouter.ai/keys"},
    "groq": {"name": "Groq", "url": "https://api.groq.com/openai/v1", "check": "/models",
             "key": "GROQ_API_KEY", "example": "gsk_...", "signup": "https://console.groq.com/keys"},
}

# --- Embeddings (turn text into vectors for similarity search) ---
# Chosen with scripts/eval_retrieval.py (18 questions, with a 1,300-chunk PDF as distractors):
# answer chunk in the top 3 for all-MiniLM-L6-v2 16/18, bge-small 17/18, bge-base 17/18 (3x slower),
# e5-small 17/18. Changing the model needs a re-index: each model gets its own collection.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"   # small (33M parameters), runs on CPU
EMBEDDING_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge expects this on questions
EMBEDDING_DOC_PREFIX = ""
# Also use keyword search (BM25) and merge the rankings. Measured no gain on the sample documents
# (it sometimes hurt with the big PDF loaded), so it's off; try it for documents full of codes or names.
HYBRID_SEARCH = False
# Optional second pass: a cross-encoder re-orders the best RERANK_CANDIDATES chunks. None = off.
# Measured on top of bge-small (top 3 of 18): none 17, ms-marco-MiniLM 16, mxbai-xsmall 15,
# bge-reranker-base 16. They rank prose well but demote spreadsheet rows, so it's off.
RERANKER_MODEL = None
RERANK_CANDIDATES = 20

# --- Chunking (how documents are split before indexing) ---
CHUNK_SIZE = 1000        # characters per chunk
CHUNK_OVERLAP = 200      # characters shared between neighbouring chunks
ROWS_PER_SECTION = 20    # spreadsheet rows grouped together before chunking

# --- Retrieval ---
# How many chunks to send to the LLM per question. Tested 3/4/5 on 12 questions: 3 was most
# accurate (11/12). Extra loosely related chunks distract a 3B model (it started "calculating"
# a target from unrelated numbers). A larger model may do better with 5.
TOP_K = 3
MIN_SCORE = 0.2          # drop chunks less similar than this (0-1) before asking the LLM
HISTORY_TURNS = 2        # recent question/answer pairs used to understand follow-up questions

# --- Summarise / Compare ---
# Characters of document text per LLM call. ~8,000 chars is about 2,000 tokens, which leaves
# plenty of the 8k-token context for instructions and the model's reply.
SUMMARY_BATCH_CHARS = 8000
COMPARE_MAX_CHUNKS = 8   # total chunks across all compared documents (split equally)

# --- Storage ---
CHROMA_DIR = BASE_DIR / "chroma_db"
UPLOAD_DIR = BASE_DIR / "uploads"
COLLECTION_NAME = "documents"
# Bump this whenever loading/chunking logic changes: every file is then re-indexed.
INDEX_VERSION = 2

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md"}
SAMPLES_DIR = BASE_DIR / "samples"
# Files never indexed (eval_questions.md holds the test answers; indexing it would be cheating)
IGNORE_FILES = {"eval_questions.md", ".gitkeep"}

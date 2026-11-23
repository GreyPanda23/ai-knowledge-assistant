"""Central settings. Change values here instead of hunting through the code."""

from pathlib import Path

BASE_DIR = Path(__file__).parent

# --- Local LLM (Ollama) ---
OLLAMA_HOST = "http://localhost:11434"
LLM_MODEL = "llama3.2:3b"        # try "llama3.1:8b" on a machine with 16 GB+ RAM
LLM_TEMPERATURE = 0.1            # low = stick closely to the documents
LLM_CONTEXT_TOKENS = 8192        # how much text the model can see at once

# --- Embeddings (turn text into vectors for similarity search) ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # small, fast, runs on CPU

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

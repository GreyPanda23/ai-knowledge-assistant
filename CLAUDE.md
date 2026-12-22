# CLAUDE.md

Personal AI Knowledge Assistant: a local RAG app over the user's documents.
This is a learning project (beginner–intermediate), so keep the code simple and readable
and explain RAG concepts when making design choices.

## Hard constraints
- **No paid APIs.** Models are listed in `config.MODEL_CHOICES`: free OpenRouter and Groq models (`config.PROVIDERS`; keys in git-ignored `.env`, never committed) plus local Ollama `llama3.2:3b` as the offline/private option. All LLM calls go through `assistant/llm.py`.
- Never print, log or commit the contents of `.env`.
- Target machine: Apple M1, **8 GB RAM**. Keep memory use low: small embedding model, few chunks per prompt.
- The model's context is about 8k tokens. Keep each prompt within budget: Q&A sends at most `config.TOP_K` chunks, Compare at most `config.COMPARE_MAX_CHUNKS`, and Summarise batches to `config.SUMMARY_BATCH_CHARS` (map-reduce).
- Every answer must cite sources as `[filename, location]` (page / sheet+rows / section).
- `TOP_K = 3` was chosen by measurement (more chunks distracted the 3B model). Re-run `scripts/evaluate.py` before changing it or the prompts.
- If the documents don't contain the answer, say so. Never make one up.

## Conventions
- Python 3.12, venv at `.venv/`. Run things with `.venv/bin/python` / `.venv/bin/pytest`.
- All settings live in `config.py`. Don't hard-code model names, paths or sizes elsewhere.
- Modules in `assistant/` hold the logic; `app.py` is UI only.
- Short docstrings plus comments that explain *why*. Type hints on public functions.
- Tests go in `tests/`, with tiny fixture files in `tests/fixtures/`. Unit tests must not need Ollama: monkeypatch `llm.chat` / `llm.chat_stream`. UI tests use Streamlit `AppTest` with temp `CHROMA_DIR`/`UPLOAD_DIR`.
- Bump `config.INDEX_VERSION` whenever loading/chunking output changes, so existing indexes rebuild. Changing `EMBEDDING_MODEL` creates a new collection automatically (re-index via the sidebar button).
- Never commit `chroma_db/`, `uploads/` or real documents in `samples/`.
- Two library modes (`config.SAVED_LIBRARY`): saved on disk for the user's own computer (`SAVED_LIBRARY=true` in `.env`), and private in-memory libraries per visitor (`assistant/libraries.py`), the default, for the hosted app. Never use `st.cache_resource`/`st.cache_data` for anything holding a visitor's documents, and never call `drop_other_collections` in private mode.
- Text from documents or the AI goes through `no_links()` before `st.markdown`, file names through `md_escape()`.
- In the app, every AI call with a cloud model must be behind `may_send` (the "Let the AI read these documents" toggle, which resets when a file is added). The local model needs no permission.
- Don't let the model calculate over spreadsheets it only partly sees: `qa.partly_seen_sheet` redirects those questions to the AI Data Analyst (`config.DATA_ANALYST_URL`) without an AI call.

## Commands
- Install: `.venv/bin/pip install -r requirements.txt`
- Test: `.venv/bin/pytest` (regenerate fixtures: `.venv/bin/python tests/make_fixtures.py`)
- Try search: `.venv/bin/python -m assistant.vector_store "question"`
- Ask: `.venv/bin/python -m assistant.qa "question"`
- Summarise: `.venv/bin/python -m assistant.summarize <file> [short|detailed]`
- Compare: `.venv/bin/python -m assistant.compare "topic" <file1> <file2> ...`
- Eval: `.venv/bin/python scripts/evaluate.py [--model GLM] [--k 5]`. Re-run after any prompt/retrieval/model change
- Search-only eval (no LLM calls, free): `.venv/bin/python scripts/eval_retrieval.py --distractors -v`. Use before changing embeddings/chunking
- Run app: `.venv/bin/streamlit run app.py` (needs `ollama serve` / `brew services start ollama`). The file watcher is off (PyTorch conflict), so restart after code edits.

## Build phases
1. Scaffold (done) · 2. Loaders + chunking (done) · 3. Vector store + retrieval (done) ·
4. Q&A with citations (done) · 5. Summarise + compare (done) · 6. Streamlit UI (done) · 7. Polish (done)

# CLAUDE.md

Personal AI Knowledge Assistant: a local RAG app over the user's documents.
This is a learning project (beginner–intermediate), so keep the code simple and readable
and explain RAG concepts when making design choices.

## Hard constraints
- **No paid APIs or API keys.** The LLM is local Ollama (`config.LLM_MODEL`, default `llama3.2:3b`).
- Target machine: Apple M1, **8 GB RAM**. Keep memory use low: small embedding model, few chunks per prompt.
- The model's context is about 8k tokens. Never send more than `config.TOP_K` chunks in one call; summarise long docs with map-reduce.
- Every answer must cite sources as `[filename, location]` (page / sheet+rows / section).
- If the documents don't contain the answer, say so. Never make one up.

## Conventions
- Python 3.12, venv at `.venv/`. Run things with `.venv/bin/python` / `.venv/bin/pytest`.
- All settings live in `config.py`. Don't hard-code model names, paths or sizes elsewhere.
- Modules in `assistant/` hold the logic; `app.py` is UI only.
- Short docstrings plus comments that explain *why*. Type hints on public functions.
- Tests go in `tests/`, with tiny fixture files in `tests/fixtures/`. Unit tests must not need Ollama: monkeypatch `llm.chat`.
- Never commit `chroma_db/`, `uploads/` or real documents in `samples/`.

## Commands
- Install: `.venv/bin/pip install -r requirements.txt`
- Test: `.venv/bin/pytest` (regenerate fixtures: `.venv/bin/python tests/make_fixtures.py`)
- Try search: `.venv/bin/python -m assistant.vector_store "question"`
- Ask: `.venv/bin/python -m assistant.qa "question"`
- Eval (needs Ollama): `.venv/bin/python scripts/evaluate.py`. Re-run after any prompt/retrieval change
- Run app: `.venv/bin/streamlit run app.py` (needs `ollama serve` / `brew services start ollama`)

## Build phases
1. Scaffold (done) · 2. Loaders + chunking (done) · 3. Vector store + retrieval (done) ·
4. Q&A with citations (done) · 5. Summarise + compare · 6. Streamlit UI · 7. Polish

# Personal AI Knowledge Assistant

Ask questions about your own documents (PDF, Word, Excel, CSV, text and Markdown notes),
summarise long files and compare what different files say, with a citation for every answer.

Everything runs **locally**: a local LLM through [Ollama](https://ollama.com) and a local
vector database (ChromaDB). You don't need an API key and your files never leave your machine.

## How it works (RAG)

```mermaid
flowchart LR
    A[Your files] --> B[Loaders<br/>text + page/sheet]
    B --> C[Chunking<br/>overlapping pieces]
    C --> D[Embeddings<br/>sentence-transformers]
    D --> E[(ChromaDB)]
    Q[Your question] --> F[Retrieve top-k chunks]
    E --> F
    F --> G[Local LLM<br/>Ollama llama3.2:3b]
    G --> H[Answer + sources]
```

## Setup

Requirements: macOS/Linux, Python 3.12, [Ollama](https://ollama.com).

```bash
# 1. Local model
brew install ollama
brew services start ollama
ollama pull llama3.2:3b

# 2. Project
git clone https://github.com/GreyPanda23/ai-knowledge-assistant.git
cd ai-knowledge-assistant
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Try search from the terminal (indexes samples/ first)
python -m assistant.vector_store "how many days of leave?"

# 4. Ask a question (needs Ollama running)
python -m assistant.qa "How many days of annual leave do employees get?"

# 5. Summarise a document (short | detailed)
python -m assistant.summarize employee_handbook.docx detailed

# 6. Compare documents on a topic
python -m assistant.compare "payment terms, termination" contract_alnoor_metals.docx contract_rheinmag.docx

# 7. Check answer quality against samples/eval_questions.md
python scripts/evaluate.py

# 8. Run the app (available from Phase 6)
streamlit run app.py
```

Settings such as the model, chunk size and number of retrieved chunks are in `config.py`.

## Project structure

```
app.py                  Streamlit UI
config.py               All settings
assistant/
  loaders.py            Read PDF / DOCX / XLSX / CSV / TXT / MD
  chunking.py           Split text into overlapping chunks
  vector_store.py       Embeddings + ChromaDB storage and search
  llm.py                Local Ollama model wrapper
  qa.py                 Question answering with citations
  summarize.py          Map-reduce summarisation
  compare.py            Cross-document comparison
scripts/evaluate.py     Answer-quality check against eval questions
tests/                  pytest tests (fixtures/ holds small sample files)
samples/                Put your own test documents here (git-ignored)
```

## Roadmap

- [x] Phase 1: Project scaffold
- [x] Phase 2: Document loading and chunking
- [x] Phase 3: Vector store and retrieval
- [x] Phase 4: Q&A with citations
- [x] Phase 5: Summarise and compare
- [ ] Phase 6: Streamlit UI
- [ ] Phase 7: Polish, tests, docs

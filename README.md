# Personal AI Knowledge Assistant

Ask questions about your own documents (PDF, Word, Excel, CSV, text and Markdown notes),
summarise long files and compare what different files say, with a citation for every answer.

**Live app:** https://ai-knowledge-assistant-vfmmvxyuz9rt6zimr7vznu.streamlit.app/ (hosted on Streamlit Community Cloud; starts empty, so upload your own files)

**Companion app:** [AI Data Analyst](https://github.com/GreyPanda23/ai-data-analyst) checks and analyses CSV and Excel files,
computing every number with pandas and SQL. This assistant reads only a few rows of a spreadsheet per question, so it sends
totals, averages and trends there instead of guessing (see *Known limits*).

Pick the model in the sidebar:
- **Free cloud models through [OpenRouter](https://openrouter.ai)** (GLM 5.3 by default, Gemma 4, Nemotron) **and [Groq](https://groq.com)** (GPT-OSS 120B, optional): much smarter and faster. They need free keys, and the excerpts you ask about are sent to the model provider. If the chosen model is busy, another free cloud model steps in and the app says which one answered.
- **A local model through [Ollama](https://ollama.com)** (Llama 3.2 3B): works offline and nothing leaves your machine, but it's small and slow on 8 GB.

The search index (ChromaDB) is always local.

## Features

| Feature | What it does |
|---|---|
| **Read many formats** | PDF (per page), Word (per heading, including tables), Excel/CSV (rows labelled with their headers), TXT and Markdown |
| **Ask questions** | Answers only from your documents and cites each fact as `[file, page/section/sheet]`. Says *"I couldn't find that in your documents"* instead of guessing. |
| **Follow-up questions** | "And in 2024?" is rewritten to "What was Northwind's revenue in 2024?" before searching |
| **Summarise** | Short (5 bullets) or detailed. Long documents use map-reduce so they fit the model. |
| **Compare** | 2 or more documents on a topic: a table, similarities and side-by-side differences, plus sources |
| **Choose your model** | Free OpenRouter and Groq cloud models, or a local offline model for private documents |

## Using the app

```bash
.venv/bin/streamlit run app.py      # then open http://localhost:8501
```

- **Sidebar:** upload files (or index the `samples/` folder), see what's indexed, remove files, and check the model status.
- **💬 Chat:** ask a question. The answer streams in with citations; expand **Sources** to see the exact text the model read (✅ marks the chunks it cited). For follow-ups, the rewritten search is shown under 🔎.
- **📝 Summarise:** pick a document and choose Short or Detailed.
- **⚖️ Compare:** pick 2 or more documents and a topic (or leave it blank for key facts and figures).

## How it works (RAG)

The model has never seen your files. RAG (Retrieval-Augmented Generation) works like an
open-book exam: find the relevant passages first, then have the model answer using only those.

```mermaid
flowchart LR
    subgraph Prepare["Prepare (once per file)"]
        A[Your files] --> B[Loaders<br/>text + page/section/sheet]
        B --> C[Chunking<br/>~1000 chars, 200 overlap]
        C --> D[Embeddings<br/>all-MiniLM-L6-v2]
        D --> E[(ChromaDB<br/>chroma_db/)]
    end
    subgraph Answer["Answer (every question)"]
        Q[Question] --> R{Follow-up?}
        R -- yes --> W[Rewrite into a<br/>standalone question]
        R -- no --> S
        W --> S[Embed + find<br/>top 3 chunks]
        E --> S
        S --> P[Prompt: rules +<br/>chunks + question]
        P --> L[Llama 3.2 3B<br/>via Ollama]
        L --> O[Answer + citations]
    end
```

- **Summarise** reads *all* of a document's chunks: it writes notes on each batch (map), then combines them (reduce).
- **Compare** searches *each* document separately, so one file can't crowd out the others.

## Setup

Requirements: macOS or Linux, Python 3.12, [Ollama](https://ollama.com), about 4 GB of free disk.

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

# 3. Free cloud models (optional but recommended)
#    Create a key at https://openrouter.ai/keys (and, optionally, https://console.groq.com/keys), then:
cp .env.example .env          # and paste your keys into .env (it's git-ignored)

# 4. Run the app
streamlit run app.py
```

### Command-line tools

```bash
python -m assistant.vector_store "how many days of leave?"          # search only (indexes samples/ first)
python -m assistant.qa "How many days of annual leave do employees get?"
python -m assistant.summarize employee_handbook.docx detailed
python -m assistant.compare "payment terms, termination" contract_alnoor_metals.docx contract_rheinmag.docx
python scripts/evaluate.py --model GLM                              # answer-quality check (needs samples/eval_questions.md)
python scripts/eval_retrieval.py --distractors -v                   # search-quality check: compare embedding models, no LLM calls
pytest                                                              # 69 tests, no Ollama needed
```

All settings (model, chunk size, chunks per question and so on) are in `config.py`.
To add a model, put it in `MODEL_CHOICES` in `config.py`: any free OpenRouter model id (see [free models](https://openrouter.ai/models?max_price=0)) or any Ollama model you've pulled. Compare models with `python scripts/evaluate.py --model "<part of its name>"`.

## Hosting on Streamlit Community Cloud

The app runs online with the OpenRouter models (the local Ollama model is hidden there automatically).

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app → Deploy a public app from GitHub**.
2. Repository: `GreyPanda23/ai-knowledge-assistant`, branch `main`, main file `app.py`.
3. **Advanced settings:** Python **3.12**, and under **Secrets** paste:
   ```toml
   OPENROUTER_API_KEY = "sk-or-..."
   GROQ_API_KEY = "gsk_..."      # optional: a second free service, used when OpenRouter is busy
   ```
4. Click **Deploy**. The first build takes a few minutes (PyTorch comes from the CPU-only index in `requirements.txt`, about 210 MB).

Things to know:
- **Who can use it:** apps from a private repository are private; invite viewers under *Share*. Everyone who uses the app spends **your** free OpenRouter and Groq limits.
- **Each visitor has a private library:** documents you upload are only visible to you, kept in memory (never saved to disk) and deleted after 60 minutes without use or when the app restarts. Other visitors can't see, search or delete them. `samples/` isn't in the repository.
- **Privacy:** uploaded files are processed on Streamlit's servers, and the excerpts you ask about go to OpenRouter or Groq. Use the local version for confidential documents.

## Project structure

```
app.py                  Streamlit UI (no logic, only calls assistant/)
config.py               All settings
.streamlit/config.toml  Streamlit settings (usage stats off, file watcher off)
assistant/
  loaders.py            Read PDF / DOCX / XLSX / CSV / TXT / MD into sections with locations
  chunking.py           Split sections into overlapping chunks
  vector_store.py       Embeddings + ChromaDB (+ optional BM25 hybrid / re-ranker): add, skip unchanged, search
  llm.py                OpenRouter, Groq and Ollama backends, switching when busy, clear fix-it errors
  libraries.py          A private in-memory library for each visitor of the hosted app
  qa.py                 Follow-up rewriting, grounded answers, citation matching
  summarize.py          Map-reduce summarisation
  compare.py            Per-document retrieval and comparison
scripts/evaluate.py     Checks answers against expected values and sources
scripts/eval_retrieval.py  Checks search alone: is the answer's chunk in the top results?
tests/                  pytest + Streamlit AppTest (fake LLM, temporary database)
samples/                Your test documents (git-ignored)
```

## Results

Measured on the Northwind sample documents (Dec 2026, 3 chunks per question):

| Model | Eval Q1–Q6 | Harder 12-question set | Time per answer |
|---|---|---|---|
| **GLM 5.3** (OpenRouter, free, default) | 6/6 | 11/12 | ~2–3 s |
| Nemotron 3 Ultra 550B (OpenRouter, free) | 6/6 | not run | ~4–9 s |
| Gemma 4 31B (OpenRouter, free) | not run: rate-limited upstream when tested | | |
| Llama 3.2 3B (local, 8 GB M1) | 6/6 | 11/12 | ~3–6 s, minutes when memory is tight |

- The cloud models cite locations exactly (`rows 2-9`), where Llama sometimes invents them (`rows 8-9`).
- Summaries (Q7–Q8) and comparisons (Q9–Q11) were checked by hand with Llama: all facts correct.
- Both models missed "How many plants…?" because search never retrieved the page that says "a third plant opened". Switching the embedding model fixed it (next table): GLM now answers "three plants … [northwind_annual_report_2025.pdf, page 2]".

### Search quality (no LLM involved)

`scripts/eval_retrieval.py` checks whether the chunk holding the answer is in the top 3, over 18 questions, with a 1,300-chunk CFA PDF loaded as distractors:

| Embedding setup | Answer chunk in top 3 |
|---|---|
| all-MiniLM-L6-v2 (previous) | 16/18 |
| **bge-small-en-v1.5 (current)** | **17/18** |
| bge-base-en-v1.5 | 17/18 (3× slower to index) |
| e5-small-v2 | 17/18 |
| any of the above + hybrid keyword search (BM25) | no gain; sometimes worse |
| bge-small + a re-ranker (ms-marco-MiniLM / mxbai-xsmall / bge-reranker-base) | 16 / 15 / 16: more often *first*, but pushed spreadsheet rows out of the top 3 |

Hybrid search and re-ranking are both built in (`HYBRID_SEARCH`, `RERANKER_MODEL` in `config.py`) but off, because they didn't help on these documents.

## What I learned about RAG

1. **The answer is only as good as the search.** If the right chunk isn't retrieved, the model can't answer. Search *always* returns something, even for unanswerable questions, so the prompt must tell the model to refuse when the text doesn't contain the answer.
2. **Chunks must make sense on their own.** Spreadsheet rows are stored as `Region: KSA | Revenue (AED m): 69`, not `KSA, 69`, because the header row usually ends up in a different chunk.
3. **Tiny chunks cause hallucinations.** A title-only chunk ("Northwind Components - Employee Handbook") made the model invent a founding year, a CEO and a headquarters, because "Northwind" is also a famous Microsoft sample database. Merging heading-only sections into the next section fixed it.
4. **More context isn't always better.** With 5 chunks, the 3B model "calculated" a 2026 target of 98 or 140 from unrelated numbers. With 3 chunks it read the correct 70. Retrieval depth is a trade-off between recall and noise, and it depends on the model.
5. **Small models need short rules and examples.** Placeholder templates got copied literally (`(<file>)`), and numbered excerpt labels got cited as "Excerpt 1". Concrete examples (few-shot prompting) fixed follow-up rewriting.
6. **Don't trust the model with what code can do.** Comparison sources are appended by code, a regular-expression check decides whether a question is a follow-up before the model rewrites it, and a fixed refusal sentence makes "not found" detectable.
7. **Map-reduce needs a termination guarantee.** Notes can be longer than their input, so each reduce round is forced to at least halve the number of batches.
8. **Measure, don't guess.** An eval script with expected answers caught regressions after every prompt or setting change.
9. **Once the model is strong, search becomes the bottleneck.** GLM 5.3 and Llama failed the same question because neither ever saw the right chunk. A search-only test (no LLM calls, so free and fast) showed a newer embedding model fixed it, and that hybrid keyword search, which sounded promising, didn't help on these documents.
10. **"Best practice" add-ons can make things worse.** A re-ranker is the textbook next step, but all three I tried ranked spreadsheet rows lower and lost correct answers from the top 3. What helps depends on your documents, which is why the search-only test exists.
11. **Vectors from different embedding models can't be mixed.** Each model gets its own index, and changing the model means re-indexing.

## Limitations

- **Search still misses some paraphrases:** "Can employees work from home?" doesn't find "Hybrid work is allowed up to 2 days per week". Changing the embedding model needs a re-index (sidebar button).
- **Local model:** good at direct facts; weaker at inference ("a third plant opened" isn't turned into "3 plants") and arithmetic. Sometimes rewords the location inside a citation (the right file, a slightly different page or row label).
- **No OCR:** scanned PDFs and images have no text layer. The app now says so instead of indexing nothing.
- **Spreadsheets: lookups yes, calculations no.** The model sees about 3 blocks of 20 rows per question. A question asking for a total, average, count, maximum or trend over a sheet it can only partly see gets a fixed reply pointing to the AI Data Analyst, with no AI call. Lookups (for example by an order number) and small sheets it sees completely are still answered. The check uses keywords, so unusual wording can slip past it.
- **Same file name means the same document:** uploading `report.pdf` replaces any indexed `report.pdf`.
- **Free cloud limits:** OpenRouter free models allow about 20 requests a minute and 50 a day, and free models are sometimes withdrawn. Groq's free GPT-OSS 120B allows 100 requests a day and about 8,000 tokens a minute. When one is busy or used up, the app tries the others; at peak times all can be busy.
- **Privacy:** with a cloud model, the app asks first: Chat, Summarise and Compare stay locked until you turn on **Let the AI read these documents**, which turns off again when you add a file. Cloud models then receive the excerpts you ask about (Summarise sends the whole document). Use the local model for private documents. The command-line tools don't ask; they're for your own computer.

## Compare with Claude Projects

As a comparison, create a Project in claude.ai, upload the same files, and paste the system prompt from `assistant/qa.py` into the Project instructions. That shows the difference between managed retrieval and the do-it-yourself RAG pipeline in this repo.

## Roadmap

- [x] Phase 1: Project scaffold
- [x] Phase 2: Document loading and chunking
- [x] Phase 3: Vector store and retrieval
- [x] Phase 4: Q&A with citations
- [x] Phase 5: Summarise and compare
- [x] Phase 6: Streamlit UI
- [x] Phase 7: Edge cases, follow-up questions, tests, docs
- [x] Free cloud models (OpenRouter) and a better embedding model
- [ ] Ideas: OCR for scanned PDFs, hosting on Streamlit Cloud, a re-ranker fine-tuned for tables

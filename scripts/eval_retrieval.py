"""Measure search quality only: is the chunk that holds the answer in the top results?

No LLM is called, so this is free, fast and repeatable. Use it to compare embedding
models and hybrid search before changing config.py.

Run:  .venv/bin/python scripts/eval_retrieval.py [--distractors] [--only NAME ...]
      --distractors also indexes uploads/ (e.g. a 1,300-chunk PDF), which makes the
      search harder and more realistic.

Each setup gets its own throwaway index under the scratch folder below; the app's
chroma_db/ is never touched.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # allow "import config" from scripts/

import config
from assistant.vector_store import Embedding, VectorStore

# (question, file that holds the answer, text that the right chunk contains)
CASES = [
    ("What was Northwind's revenue in 2025?", "northwind_annual_report_2025.pdf", "AED 465 million"),
    ("How many days of annual leave do employees get?", "employee_handbook.docx", "30 calendar days"),
    ("What is the late delivery penalty with Rheinmag?", "contract_rheinmag.docx", "0.5% of order value"),
    ("What was Q4 revenue in KSA?", "sales_2025.xlsx", "Quarter: Q4 | Region: KSA"),
    ("What price was set for the NW-Sense X2?", "meeting_notes_oct2025.md", "AED 350"),
    ("What is the 2026 target for Oman?", "sales_2025.xlsx", "Region: Oman | Target Revenue"),
    ("What was Q3 revenue in Oman?", "sales_2025.xlsx", "Quarter: Q3 | Region: Oman"),
    ("What are the payment terms with Al Noor?", "contract_alnoor_metals.docx", "net 60"),
    ("How many plants does Northwind operate in 2025?", "northwind_annual_report_2025.pdf", "third plant"),
    ("How many unused leave days can be carried over?", "employee_handbook.docx", "10 unused"),
    ("What share of purchases came from the top three suppliers in 2024?", "northwind_annual_report_2024.pdf", "52%"),
    ("What new risk was added in 2025?", "northwind_annual_report_2025.pdf", "phishing"),
    ("Which expense claims need director approval?", "employee_handbook.docx", "AED 5,000"),
    ("Which country's law governs the Rheinmag contract?", "contract_rheinmag.docx", "Governing law: Germany"),
    ("When is the Muscat capacity plan due?", "meeting_notes_oct2025.md", "30 October"),
    ("Can employees work from home?", "employee_handbook.docx", "Hybrid work"),
    ("What was production capacity in 2024?", "northwind_annual_report_2024.pdf", "2.4 million"),
    ("How much notice is needed to end the Al Noor agreement?", "contract_alnoor_metals.docx", "90 days"),
]

BGE_QUERY = "Represent this sentence for searching relevant passages: "
SETUPS = {
    "MiniLM (current)":      (Embedding("all-MiniLM-L6-v2"), False),
    "MiniLM + hybrid":       (Embedding("all-MiniLM-L6-v2"), True),
    "bge-small":             (Embedding("BAAI/bge-small-en-v1.5", BGE_QUERY), False),
    "bge-small + hybrid":    (Embedding("BAAI/bge-small-en-v1.5", BGE_QUERY), True),
    "bge-base":              (Embedding("BAAI/bge-base-en-v1.5", BGE_QUERY), False),
    "bge-base + hybrid":     (Embedding("BAAI/bge-base-en-v1.5", BGE_QUERY), True),
    "e5-small":              (Embedding("intfloat/e5-small-v2", "query: ", "passage: "), False),
    "e5-small + hybrid":     (Embedding("intfloat/e5-small-v2", "query: ", "passage: "), True),
}
BGE_SMALL = Embedding("BAAI/bge-small-en-v1.5", BGE_QUERY)
# Re-rankers are tried on top of the current embedding model: (embedding, hybrid, reranker)
RERANK_SETUPS = {
    "bge-small + ms-marco-MiniLM rerank": (BGE_SMALL, False, "cross-encoder/ms-marco-MiniLM-L6-v2"),
    "bge-small + mxbai-xsmall rerank":    (BGE_SMALL, False, "mixedbread-ai/mxbai-rerank-xsmall-v1"),
    "bge-small + bge-reranker-base":      (BGE_SMALL, False, "BAAI/bge-reranker-base"),
}
SCRATCH = Path(tempfile.gettempdir()) / "knowledge-assistant-retrieval-eval"


def rank_of_answer(store: VectorStore, question: str, source: str, snippet: str, k: int = 10) -> int | None:
    """1-based position of the first chunk containing the answer, or None if not in the top k."""
    for i, r in enumerate(store.retrieve(question, k=k), start=1):
        if r.chunk.source == source and snippet in r.chunk.text:
            return i
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--distractors", action="store_true", help="also index uploads/")
    parser.add_argument("--only", nargs="*", help="run only setups whose name contains these words")
    parser.add_argument("-v", "--verbose", action="store_true", help="list misses")
    args = parser.parse_args()

    every = {n: (e, h, None) for n, (e, h) in SETUPS.items()} | RERANK_SETUPS
    setups = {n: s for n, s in every.items() if not args.only or any(o.lower() in n.lower() for o in args.only)}
    folders = [config.SAMPLES_DIR] + ([config.UPLOAD_DIR] if args.distractors and config.UPLOAD_DIR.exists() else [])
    print(f"{len(CASES)} questions · indexing: {', '.join(f.name + '/' for f in folders)}\n")
    print(f"{'setup':22} {'top-1':>6} {'top-3':>6} {'top-5':>6}   misses at top-{config.TOP_K}")

    for name, (embedding, hybrid, reranker) in setups.items():
        start = time.time()
        store = VectorStore(persist_dir=SCRATCH / ("distractors" if args.distractors else "samples"),
                            embedding=embedding, hybrid=hybrid, reranker=reranker)
        for folder in folders:
            store.index_folder(folder)   # unchanged files are skipped on re-runs
        ranks = [rank_of_answer(store, q, src, snip) for q, src, snip in CASES]
        hits = {n: sum(1 for r in ranks if r and r <= n) for n in (1, 3, 5)}
        misses = [CASES[i][0] for i, r in enumerate(ranks) if not r or r > config.TOP_K]
        print(f"{name:22} {hits[1]:>3}/{len(CASES)} {hits[3]:>3}/{len(CASES)} {hits[5]:>3}/{len(CASES)}"
              f"   {len(misses)}  ({time.time() - start:.0f}s)")
        if args.verbose:
            for q in misses:
                print(f"{'':25}- {q}")


if __name__ == "__main__":
    main()

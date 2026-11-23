"""Compare what several documents say about a topic.

Why not just run one search across all files? Because one document can
dominate the results. If the 2025 report matches "revenue" a little better,
all 5 chunks might come from it and the 2024 report never reaches the model.
So we retrieve *per document* and give each file an equal share of the prompt.

Try it from the terminal:
    .venv/bin/python -m assistant.compare "payment terms" contract_alnoor_metals.docx contract_rheinmag.docx
"""

import sys
from dataclasses import dataclass, field

import config
from assistant import llm
from assistant.qa import tidy
from assistant.vector_store import SearchResult, VectorStore

# Design notes:
# - Small models often get "increased/decreased" wrong, so Differences states both values
#   side by side and lets the reader see the direction.
# - Citations are added by code afterwards (see add_sources), because a 3B model often
#   drops them inside tables.
SYSTEM_PROMPT = """You compare documents accurately.
Rules:
1. Use only the excerpts provided. Do not guess or add outside knowledge.
2. Copy values exactly as written. If a document has no information on a point, write "not stated".
3. Report what each document says. Do not describe something as done if the text says it is planned or proposed.

Answer in this format:
### Comparison
A markdown table: one row per aspect, one column per document (use the file names as column headers).
### Similarities
Bullet points: only aspects where the documents say the same thing. Write "None" if there are none.
### Differences
One bullet per aspect that differs, giving each document's value and file name, like this example:
- Delivery time: 10 days (offer_a.docx) vs 14 days (offer_b.pdf)
Do not use words like increased or decreased."""

DEFAULT_TOPIC = "key facts, figures and terms"


@dataclass
class Comparison:
    topic: str
    documents: list[str]
    text: str
    sources: dict[str, list[SearchResult]] = field(default_factory=dict)   # per document


def gather_excerpts(documents: list[str], topic: str, store: VectorStore) -> dict[str, list[SearchResult]]:
    """Retrieve the best chunks for the topic from each document separately."""
    per_doc = max(1, config.COMPARE_MAX_CHUNKS // len(documents))   # equal share per document
    return {doc: store.retrieve(topic, k=per_doc, sources=[doc]) for doc in documents}


def build_prompt(topic: str, excerpts: dict[str, list[SearchResult]]) -> str:
    parts = []
    for doc, results in excerpts.items():
        body = "\n\n".join(f"--- Source: {r.chunk.citation} ---\n{r.chunk.text}" for r in results)
        parts.append(f"===== Document: {doc} =====\n{body or '(no relevant text found)'}")
    return "\n\n".join(parts) + f"\n\nCompare these documents on: {topic}"


def compare_documents(documents: list[str], store: VectorStore, topic: str = "") -> Comparison:
    if len(documents) < 2:
        raise ValueError("Pick at least two documents to compare.")
    topic = topic.strip() or DEFAULT_TOPIC
    excerpts = gather_excerpts(documents, topic, store)
    text = llm.chat(SYSTEM_PROMPT, build_prompt(topic, excerpts))
    return Comparison(topic, documents, add_sources(tidy(text), excerpts), excerpts)


def add_sources(text: str, excerpts: dict[str, list[SearchResult]]) -> str:
    """Append the exact chunks each document contributed, so every comparison is traceable."""
    lines = ["", "### Sources"]
    for doc, results in excerpts.items():
        cites = ", ".join(r.chunk.citation for r in results) or "no relevant text found"
        lines.append(f"- **{doc}**: {cites}")
    return text.rstrip() + "\n" + "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit('Usage: python -m assistant.compare "topic" file1 file2 [file3 ...]')
    llm.check_ready()
    store = VectorStore()
    store.index_folder()
    result = compare_documents(sys.argv[2:], store, sys.argv[1])
    print(result.text)

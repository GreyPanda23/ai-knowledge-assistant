r"""Summarise a whole document.

Q&A only needs a few relevant chunks, but a summary needs the *whole*
document, which may not fit in the model's context window. So we use
map-reduce:

    chunks -> [batch 1] [batch 2] [batch 3]     group chunks into batches that fit
               |         |         |
    MAP:     notes 1   notes 2   notes 3        summarise each batch separately
               \         |        /
    REDUCE:       final summary                 combine the notes (repeat if still too long)

Short documents that fit in one batch skip straight to a single call.

Try it from the terminal:
    .venv/bin/python -m assistant.summarize employee_handbook.docx [short|detailed]
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass, field

import config
from assistant import llm
from assistant.chunking import Chunk
from assistant.qa import tidy
from assistant.vector_store import VectorStore

STYLES = {
    "short": "Write exactly 5 bullet points covering the most important facts and figures.",
    "detailed": "Write a structured summary: a one-sentence overview, then short headed sections "
                "with bullet points covering all key facts, figures, dates and obligations.",
}
# Repeated at the end of every request: small models follow the last instruction most reliably.
CITE_REMINDER = "Every bullet must end with its source label, e.g. [file.pdf, page 1]."

SYSTEM_PROMPT = """You summarise documents accurately.
Rules:
1. Use only information in the text provided. Do not add outside knowledge, opinions or interpretations.
2. Keep exact numbers, names and dates.
3. End each bullet with its source label copied exactly, e.g. [report.pdf, page 2]."""

NO_FACTS = "NO FACTS"
MAP_INSTRUCTION = ("Write concise bullet-point notes of every important fact and figure in this part "
                   "of the document. End each bullet with its source label. "
                   f"If this part contains no facts (for example only a title), reply with exactly: {NO_FACTS}")
REDUCE_INSTRUCTION = ("These are notes from consecutive parts of one document. Combine them into a "
                      "single summary, removing repetition. Keep the source labels.")


@dataclass
class Summary:
    source: str
    text: str
    llm_calls: int = 0
    chunks: list[Chunk] = field(default_factory=list)


def make_batches(texts: list[str], max_chars: int, min_items: int = 1) -> list[list[str]]:
    """Group texts in order into batches whose total length stays under max_chars.

    `min_items` forces at least that many texts per batch (except possibly the last),
    even if that exceeds max_chars. The reduce step uses 2 so each round at least
    halves the number of batches and is guaranteed to finish.
    """
    batches, current, size = [], [], 0
    for text in texts:
        if len(current) >= min_items and size + len(text) > max_chars:
            batches.append(current)
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        batches.append(current)
    return batches


def summarize_document(source: str, store: VectorStore, style: str = "short",
                       on_progress: Callable[[str], None] | None = None) -> Summary:
    """Summarise one indexed document. `style` is "short" or "detailed".

    `on_progress` receives status messages (the UI uses this to show progress).
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {list(STYLES)}")
    report = on_progress or (lambda msg: None)
    chunks = store.get_document_chunks(source)
    if not chunks:
        raise ValueError(f"'{source}' is not indexed.")

    calls = 0
    # Each chunk is labelled with its citation so summaries can point back to pages/sections.
    texts = [f"--- Source: {c.citation} ---\n{c.text}" for c in chunks]
    batches = make_batches(texts, config.SUMMARY_BATCH_CHARS)

    # Only loops when the document doesn't fit in one call.
    # Round 0 is MAP (chunks -> notes); later rounds are REDUCE (notes -> fewer notes).
    rounds = 0
    while len(batches) > 1:
        instruction = MAP_INSTRUCTION if rounds == 0 else REDUCE_INSTRUCTION
        notes = []
        for i, batch in enumerate(batches, start=1):
            report(f"{'Summarising part' if rounds == 0 else 'Combining notes'} {i} of {len(batches)}…")
            note = llm.chat(SYSTEM_PROMPT, f"{instruction}\n\n" + "\n\n".join(batch))
            calls += 1
            if NO_FACTS not in note.upper():
                notes.append(note)
        if not notes:
            notes = ["\n\n".join(texts)]   # nothing usable came back: fall back to the raw text
        # Notes can be longer than their input, so force at least 2 per batch to guarantee progress.
        batches = make_batches(notes, config.SUMMARY_BATCH_CHARS, min_items=2)
        rounds += 1

    report("Writing final summary…")
    intro = f"Document: {source}\n\n"
    if rounds:
        intro += "Below are notes from consecutive parts of this document.\n\n"
    final = llm.chat(SYSTEM_PROMPT, intro + "\n\n".join(batches[0]) + f"\n\n{STYLES[style]} {CITE_REMINDER}")
    return Summary(source, tidy(final), calls + 1, chunks)


if __name__ == "__main__":
    llm.check_ready()
    store = VectorStore()
    store.index_folder()
    name = sys.argv[1] if len(sys.argv) > 1 else "employee_handbook.docx"
    style = sys.argv[2] if len(sys.argv) > 2 else "short"
    result = summarize_document(name, store, style, on_progress=print)
    print(f"\n{result.text}\n\n({result.llm_calls} LLM call(s), {len(result.chunks)} chunks)")

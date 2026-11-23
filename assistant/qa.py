"""Step 4 of RAG: answer a question using retrieved chunks.

    question -> retrieve top chunks -> put ONLY those chunks in the prompt
             -> LLM answers from them and cites [file, location]

The model never sees your whole library, only the few chunks that search
judged relevant. That's why answers can be grounded and cited, and also why
a bad retrieval step means a bad answer.

Try it from the terminal:
    .venv/bin/python -m assistant.qa "How many days of annual leave do employees get?"
"""

import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field

import config
from assistant import llm
from assistant.vector_store import SearchResult, VectorStore

NOT_FOUND = "I couldn't find that in your documents."

# Design notes:
# - Small local models follow short, concrete rules better than long essays.
# - Each excerpt is labelled with the exact citation text, so the model can copy it
#   instead of inventing a format.
# - The NOT_FOUND sentence is fixed so the app (and the eval script) can detect it.
SYSTEM_PROMPT = f"""You are a careful assistant that answers questions using ONLY the document excerpts provided.

Rules:
1. Use only facts stated in the excerpts. Do not use outside knowledge or guess.
2. After every fact, copy its source label exactly as written, e.g. [report.pdf, page 2]. Do not change or shorten it.
3. If the excerpts do not contain the answer, reply with exactly: {NOT_FOUND}
4. If excerpts disagree, say so and cite both.
5. Be concise: answer first, then any short supporting detail. Do not mention "excerpts"."""


@dataclass
class Answer:
    text: str
    sources: list[SearchResult] = field(default_factory=list)   # chunks the model was shown
    cited: list[str] = field(default_factory=list)              # citations that appear in the answer

    @property
    def found(self) -> bool:
        return NOT_FOUND.lower().rstrip(".") not in self.text.lower()


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Put the retrieved excerpts and the question into one user message."""
    # Label by citation, not "Excerpt 1": numbered labels tempt the model to cite "Excerpt 1".
    excerpts = "\n\n".join(f"--- Source: {r.chunk.citation} ---\n{r.chunk.text}" for r in results)
    return f"Document excerpts:\n\n{excerpts}\n\n--- End of excerpts ---\n\nQuestion: {question}"


def find_citations(text: str, results: list[SearchResult]) -> list[str]:
    """Return the retrieved citations the answer actually mentions.

    Exact citations count first. If a file is mentioned but its location was
    reworded (small models sometimes do this), credit that file's best-matching chunk.
    """
    cited = [r.chunk.citation for r in results if r.chunk.citation in text]
    cited_files = {r.chunk.source for r in results if r.chunk.citation in cited}
    for r in results:   # results are sorted best-first
        if r.chunk.source in text and r.chunk.source not in cited_files:
            cited.append(r.chunk.citation)
            cited_files.add(r.chunk.source)
    return list(dict.fromkeys(cited))   # drop duplicates, keep order


def tidy(text: str) -> str:
    """Fix a common small-model quirk: "[Source: [file, page 1]]" -> "[file, page 1]"."""
    return re.sub(r"\[Source:\s*(\[[^\]]+\])\]", r"\1", text)


def retrieve_for(question: str, store: VectorStore, k: int = config.TOP_K,
                 sources: list[str] | None = None) -> list[SearchResult]:
    """Search, then drop chunks too dissimilar to be useful (less noise for a small model)."""
    return [r for r in store.retrieve(question, k=k, sources=sources) if r.score >= config.MIN_SCORE]


def answer_question(question: str, store: VectorStore, k: int = config.TOP_K,
                    sources: list[str] | None = None) -> Answer:
    results = retrieve_for(question, store, k, sources)
    if not results:
        return Answer(NOT_FOUND)   # nothing relevant: don't even ask the LLM
    text = tidy(llm.chat(SYSTEM_PROMPT, build_prompt(question, results)))
    return Answer(text, results, find_citations(text, results))


def stream_answer(question: str, store: VectorStore, k: int = config.TOP_K,
                  sources: list[str] | None = None) -> tuple[list[SearchResult], Iterator[str]]:
    """Streaming version for the UI: returns the sources now and the text as it's generated."""
    results = retrieve_for(question, store, k, sources)
    if not results:
        return [], iter([NOT_FOUND])
    return results, llm.chat_stream(SYSTEM_PROMPT, build_prompt(question, results))


if __name__ == "__main__":
    llm.check_ready()
    store = VectorStore()
    store.index_folder()
    question = " ".join(sys.argv[1:]) or "How many days of annual leave do employees get?"
    answer = answer_question(question, store)
    print(f"Q: {question}\n\nA: {answer.text}\n")
    print("Sources shown to the model:")
    for r in answer.sources:
        mark = "cited" if r.chunk.citation in answer.cited else "     "
        print(f"  {mark}  {r.score:.2f}  {r.chunk.citation}")

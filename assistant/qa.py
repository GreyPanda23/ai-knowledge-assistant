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
from pathlib import Path

import config
from assistant import llm
from assistant.vector_store import SearchResult, VectorStore

NOT_FOUND = "I couldn't find that in your documents."

# Follow-up questions ("and in 2024?") can't be searched on their own, so we first ask the
# model to rewrite them into a standalone question using the recent conversation.
# Small models learn this much better from examples than from rules (few-shot prompting).
# The examples use made-up companies so they can't leak into answers about your documents.
CONDENSE_PROMPT = """Rewrite the user's latest question so it can be understood without the conversation.
Keep any new details in the latest question (a new year, name or metric); they replace the earlier ones.
If the latest question is already clear on its own, return it unchanged.
Return ONLY the rewritten question. Do not answer it.

Examples:
Conversation: User: What was Acme's revenue in 2021?
Latest question: And in 2020?
Rewritten question: What was Acme's revenue in 2020?

Conversation: User: What was Acme's revenue in 2020?
Latest question: What about operating costs?
Rewritten question: What were Acme's operating costs in 2020?

Conversation: User: What is the notice period in the Zenith contract?
Latest question: And for the Orbit contract?
Rewritten question: What is the notice period in the Orbit contract?

Conversation: User: What colour was chosen for the Model K logo?
Latest question: Who chose it?
Rewritten question: Who chose the colour for the Model K logo?

Conversation: User: What is the refund policy?
Latest question: How many vacation days do staff get?
Rewritten question: How many vacation days do staff get?"""

# Design notes:
# - Small local models follow short, concrete rules better than long essays.
# - Each excerpt is labelled with the exact citation text, so the model can copy it
#   instead of inventing a format.
# - The NOT_FOUND sentence is fixed so the app (and the eval script) can detect it.
SYSTEM_PROMPT = f"""You are a careful assistant that answers questions using ONLY the document excerpts provided.

Rules:
1. Use only facts stated in the excerpts. Do not use outside knowledge or guess.
2. After every fact, add the label shown after "Source:" in square brackets, copied exactly. Do not change or shorten it.
3. If the excerpts do not contain the answer, reply with exactly: {NOT_FOUND}
4. Copy numbers exactly as written. Do not calculate new numbers unless the question asks for a calculation.
5. If excerpts disagree, say so and cite both.
6. Be concise: answer first, then any short supporting detail. Do not mention "excerpts"."""


# --- Calculations over spreadsheets go to the AI Data Analyst ---
# Search shows the model a few chunks of about 20 rows each. That's fine for looking up a row, but a total, average
# or "highest" over a bigger sheet would be computed from the rows it happened to see: a confident, wrong number.
# The AI Data Analyst calculates such answers from every row with pandas/SQL, so those questions are sent there.
SPREADSHEETS = {".xlsx", ".csv"}
CALCULATION = re.compile(
    r"\b(total|totals|sum|average|avg|mean|median|overall|altogether|how many|how much|count|number of|"
    r"highest|lowest|largest|smallest|biggest|most|least|maximum|minimum|max|min|top|bottom|rank|ranking|"
    r"trend|trends|growth|grow|grew|increase|increased|decrease|decreased|change|changed|percentage|percent|share|"
    r"per (?:month|year|quarter|week|day|region|product|customer)|by (?:month|year|quarter|week|region|product|customer))\b",
    re.IGNORECASE)
# An order number, invoice code or other ID means "look up these rows", not "calculate over the sheet".
# Years (2025) and quarters (Q4) don't count: "total revenue in 2025" is still a calculation.
IDENTIFIER = re.compile(r"\b(?:[A-Za-z]+-\d+[\w-]*|[A-Za-z]{2,}\d{3,}|(?!(?:19|20)\d\d\b)\d{3,})\b")
SPREADSHEET_MATH = ("This needs a calculation across {sheet}, and I can only read a few rows of it at a time, so I "
                    "could give you a wrong number. The AI Data Analyst calculates answers like this from every row. "
                    "Here I can still look up specific rows, for example by an order number.")


def partly_seen_sheet(question: str, results: list[SearchResult], store: VectorStore) -> str | None:
    """If the question asks for a calculation over a spreadsheet the model would only see part of, name that sheet.
    A sheet whose rows were all retrieved is fine: then the model sees all of it."""
    if not CALCULATION.search(question) or IDENTIFIER.search(question):
        return None
    shown: dict[tuple[str, str], int] = {}
    for r in results:
        if Path(r.chunk.source).suffix.lower() in SPREADSHEETS:
            key = (r.chunk.source, _sheet(r.chunk.location))
            shown[key] = shown.get(key, 0) + 1
    for (source, sheet), count in shown.items():
        in_library = sum(1 for loc in store.chunk_locations(source) if _sheet(loc) == sheet)
        if in_library > count:
            return f"{source} ({sheet})" if sheet else source
    return None


def _sheet(location: str) -> str:
    """"sheet 'Sales', rows 2-21" -> "sheet 'Sales'"; a CSV's "rows 2-21" -> ""."""
    return location.rsplit("rows", 1)[0].strip(" ,")


def is_spreadsheet_redirect(text: str) -> bool:
    return text.startswith(SPREADSHEET_MATH.split("{sheet}")[0])


@dataclass
class Answer:
    text: str
    sources: list[SearchResult] = field(default_factory=list)   # chunks the model was shown
    cited: list[str] = field(default_factory=list)              # citations that appear in the answer
    query: str = ""                                             # the (possibly rewritten) question searched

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


FOLLOW_UP_STARTS = ("and ", "what about", "how about", "also ", "same ", "but ", "then ", "so ")
REFERENCE_WORDS = {"it", "its", "this", "that", "these", "those", "they", "them", "their",
                   "he", "she", "him", "her", "his", "there", "same", "above", "previous", "earlier"}


def looks_like_follow_up(question: str) -> bool:
    """Cheap check before asking the model to rewrite anything.

    The 3B model sometimes "rewrites" a perfectly clear new question into the previous
    topic, so we only rewrite questions that actually depend on the conversation.
    """
    q = question.strip().lower()
    words = re.findall(r"[a-z']+", q)
    return (q.startswith(FOLLOW_UP_STARTS)
            or any(w in REFERENCE_WORDS for w in words)
            or len(words) <= 3)


def condense_question(question: str, history: list[tuple[str, str]] | None = None) -> str:
    """Turn a follow-up into a standalone question. `history` is [(user, assistant), ...], oldest first.

    Returns the question unchanged (no LLM call) when there's no history or it
    doesn't look like a follow-up.
    """
    if not history or not looks_like_follow_up(question):
        return question
    recent = history[-config.HISTORY_TURNS:]
    # Answers are trimmed: the rewrite needs the topic, not every detail.
    convo = "\n".join(f"User: {q}\nAssistant: {a[:300]}" for q, a in recent)
    rewritten = llm.chat(CONDENSE_PROMPT, f"Conversation:\n{convo}\n\nLatest question: {question}\n\nRewritten question:")
    rewritten = rewritten.strip().splitlines()[0].strip(' "\'') if rewritten.strip() else ""
    # Guard against the model answering instead of rewriting.
    if not rewritten or len(rewritten) > 3 * len(question) + 150:
        return question
    return rewritten


def retrieve_for(question: str, store: VectorStore, k: int = config.TOP_K,
                 sources: list[str] | None = None) -> list[SearchResult]:
    """Search, then drop chunks too dissimilar to be useful (less noise for a small model)."""
    return [r for r in store.retrieve(question, k=k, sources=sources) if r.score >= config.MIN_SCORE]


def answer_question(question: str, store: VectorStore, k: int = config.TOP_K,
                    sources: list[str] | None = None,
                    history: list[tuple[str, str]] | None = None) -> Answer:
    query = condense_question(question, history)
    results = retrieve_for(query, store, k, sources)
    if not results:
        return Answer(NOT_FOUND, query=query)   # nothing relevant: don't even ask the LLM
    sheet = partly_seen_sheet(query, results, store)
    if sheet:
        return Answer(SPREADSHEET_MATH.format(sheet=sheet), results, query=query)   # no AI call either
    text = tidy(llm.chat(SYSTEM_PROMPT, build_prompt(query, results)))
    return Answer(text, results, find_citations(text, results), query)


def stream_answer(question: str, store: VectorStore, k: int = config.TOP_K,
                  sources: list[str] | None = None) -> tuple[list[SearchResult], Iterator[str]]:
    """Streaming version for the UI: returns the sources now and the text as it's generated."""
    results = retrieve_for(question, store, k, sources)
    if not results:
        return [], iter([NOT_FOUND])
    sheet = partly_seen_sheet(question, results, store)
    if sheet:
        return results, iter([SPREADSHEET_MATH.format(sheet=sheet)])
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

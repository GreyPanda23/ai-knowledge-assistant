"""Q&A tests use a fake LLM, so they run fast and don't need Ollama."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant import llm, qa
from assistant.chunking import Chunk
from assistant.vector_store import SearchResult, VectorStore

FIXTURES = Path(__file__).parent / "fixtures"


def result(source: str, location: str, text: str = "some text", score: float = 0.8) -> SearchResult:
    return SearchResult(Chunk(text, source, location, 0), score)


@pytest.fixture
def store(tmp_path):
    s = VectorStore(persist_dir=tmp_path / "db", collection_name="test_docs")
    s.index_folder(FIXTURES)
    return s


def test_prompt_labels_each_excerpt_with_its_citation():
    prompt = qa.build_prompt("What?", [result("a.pdf", "page 1", "Alpha"), result("b.docx", "section: X", "Beta")])
    assert "--- Source: [a.pdf, page 1] ---\nAlpha" in prompt
    assert "[b.docx, section: X]" in prompt
    assert prompt.endswith("Question: What?")


def test_find_citations_exact_and_loose():
    results = [result("a.pdf", "page 1"), result("a.pdf", "page 2"), result("b.docx", "section: X")]
    assert qa.find_citations("Fact [a.pdf, page 2].", results) == ["[a.pdf, page 2]"]
    # Model reworded the location: still credit the file once.
    assert qa.find_citations("Fact [b.docx, rows 3-4].", results) == ["[b.docx, section: X]"]
    assert qa.find_citations("No sources here.", results) == []


def test_tidy_unwraps_source_prefix():
    assert qa.tidy("30 days. [Source: [h.docx, section: Leave]]") == "30 days. [h.docx, section: Leave]"


def test_answer_found_flag():
    assert qa.Answer("30 days [h.docx, page 1]").found
    assert not qa.Answer(qa.NOT_FOUND).found


def test_empty_store_refuses_without_calling_llm(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *a: pytest.fail("LLM should not be called"))
    empty = VectorStore(persist_dir=tmp_path / "empty", collection_name="test_docs")
    assert qa.answer_question("anything?", empty).text == qa.NOT_FOUND


def test_answer_question_sends_retrieved_chunks_and_records_citations(store, monkeypatch):
    seen = {}

    def fake_chat(system, user):
        seen["system"], seen["user"] = system, user
        return "Employees get 25 days of leave [sample.docx, section: Leave Policy]."

    monkeypatch.setattr(llm, "chat", fake_chat)
    answer = qa.answer_question("How many leave days?", store)
    assert "ONLY the document excerpts" in seen["system"]
    assert "25 days" in seen["user"]                       # the retrieved chunk reached the prompt
    assert answer.cited == ["[sample.docx, section: Leave Policy]"]
    assert answer.found


def test_sources_filter_is_respected(store, monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda s, u: "ok")
    answer = qa.answer_question("leave", store, sources=["sample.txt"])
    assert {r.chunk.source for r in answer.sources} <= {"sample.txt"}


def test_check_ready_reports_how_to_fix(monkeypatch):
    def down():
        raise ConnectionError("refused")

    llm.use("Llama 3.2 3B · local (offline, private)")
    monkeypatch.setattr(llm, "get_ollama_client", lambda: SimpleNamespace(list=down))
    with pytest.raises(llm.LLMUnavailable, match="brew services start ollama"):
        llm.check_ready()

    no_models = SimpleNamespace(list=lambda: SimpleNamespace(models=[]))
    monkeypatch.setattr(llm, "get_ollama_client", lambda: no_models)
    with pytest.raises(llm.LLMUnavailable, match="ollama pull"):
        llm.check_ready()
    llm.use(llm.config.DEFAULT_MODEL)


@pytest.mark.parametrize("question, expected", [
    ("And in 2024?", True),
    ("What about net profit?", True),
    ("Who decided it?", True),
    ("Their address?", True),
    ("How many days of annual leave do employees get?", False),
    ("What is the 2026 revenue target for Oman?", False),
])
def test_looks_like_follow_up(question, expected):
    assert qa.looks_like_follow_up(question) is expected


def test_condense_skips_llm_without_history_or_for_standalone_questions(monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *a: pytest.fail("LLM should not be called"))
    assert qa.condense_question("And in 2024?", history=[]) == "And in 2024?"
    history = [("What was revenue in 2025?", "AED 465 million")]
    assert qa.condense_question("What is the leave policy for employees?", history) == \
        "What is the leave policy for employees?"


def test_condense_rewrites_follow_up_using_recent_history(monkeypatch):
    seen = {}

    def fake_chat(system, user):
        seen["user"] = user
        return '"What was revenue in 2024?"\nExtra explanation the model added.'

    monkeypatch.setattr(llm, "chat", fake_chat)
    history = [("Old question", "old answer")] * 5 + [("What was revenue in 2025?", "AED 465 million")]
    assert qa.condense_question("And in 2024?", history) == "What was revenue in 2024?"   # quotes + extra lines stripped
    assert seen["user"].count("User:") == qa.config.HISTORY_TURNS                       # only recent turns sent
    assert "What was revenue in 2025?" in seen["user"]


def test_condense_falls_back_if_model_answers_instead(monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *a: "Revenue in 2024 was AED 412 million, " * 20)
    assert qa.condense_question("And in 2024?", [("Revenue 2025?", "465")]) == "And in 2024?"


def test_answer_question_uses_rewritten_query(store, monkeypatch):
    replies = iter(["How many days of leave do employees get?", "25 days [sample.docx, section: Leave Policy]"])
    monkeypatch.setattr(llm, "chat", lambda s, u: next(replies))
    answer = qa.answer_question("And what about it?", store, history=[("Leave?", "Some answer")])
    assert answer.query == "How many days of leave do employees get?"
    assert answer.sources[0].chunk.source == "sample.docx"

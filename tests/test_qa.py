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

    monkeypatch.setattr(llm, "get_client", lambda: SimpleNamespace(list=down))
    with pytest.raises(llm.OllamaUnavailable, match="brew services start ollama"):
        llm.check_ready()

    no_models = SimpleNamespace(list=lambda: SimpleNamespace(models=[]))
    monkeypatch.setattr(llm, "get_client", lambda: no_models)
    with pytest.raises(llm.OllamaUnavailable, match="ollama pull"):
        llm.check_ready()

"""Summarise and Compare tests use a fake LLM, so they run fast and don't need Ollama."""

from pathlib import Path

import pytest

import config
from assistant import compare, llm, summarize
from assistant.vector_store import VectorStore

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def store(tmp_path):
    s = VectorStore(persist_dir=tmp_path / "db", collection_name="test_docs")
    s.index_folder(FIXTURES)
    return s


class FakeLLM:
    """Records every prompt and returns a canned reply."""

    def __init__(self, reply="- a fact [x, page 1]"):
        self.reply = reply
        self.prompts: list[str] = []

    def __call__(self, system, user):
        self.prompts.append(user)
        return self.reply(user) if callable(self.reply) else self.reply


# --- make_batches -----------------------------------------------------------

def test_make_batches_respects_size_and_order():
    assert summarize.make_batches(["aaaa", "bbbb", "cc"], max_chars=8) == [["aaaa", "bbbb"], ["cc"]]


def test_make_batches_min_items_always_shrinks():
    # Every text is bigger than the limit; min_items=2 still pairs them up so a reduce round makes progress.
    texts = ["x" * 50] * 5
    assert len(summarize.make_batches(texts, max_chars=10)) == 5
    assert len(summarize.make_batches(texts, max_chars=10, min_items=2)) == 3


# --- summarise --------------------------------------------------------------

def test_short_document_uses_one_call(store, monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "chat", fake)
    result = summarize.summarize_document("sample.docx", store, "short")
    assert result.llm_calls == 1
    assert "25 days" in fake.prompts[0]                          # the document text was sent
    assert "[sample.docx, section: Leave Policy]" in fake.prompts[0]   # with citation labels
    assert "exactly 5 bullet points" in fake.prompts[0]


def test_long_document_uses_map_reduce_and_terminates(store, monkeypatch):
    # Notes longer than the batch size used to loop forever; this must now finish.
    monkeypatch.setattr(config, "SUMMARY_BATCH_CHARS", 30)
    fake = FakeLLM(reply="- a very long note that is much longer than thirty characters [x, page 1]")
    monkeypatch.setattr(llm, "chat", fake)
    progress = []
    result = summarize.summarize_document("sample.docx", store, "detailed", on_progress=progress.append)
    assert result.llm_calls > 1
    assert any("Summarising part" in p for p in progress)
    assert progress[-1] == "Writing final summary…"
    assert "notes from consecutive parts" in fake.prompts[-1]


def test_no_facts_notes_are_dropped(store, monkeypatch):
    monkeypatch.setattr(config, "SUMMARY_BATCH_CHARS", 30)
    fake = FakeLLM(reply=lambda user: summarize.NO_FACTS if "Leave Policy" in user else "- real fact")
    monkeypatch.setattr(llm, "chat", fake)
    summarize.summarize_document("sample.docx", store, "short")
    assert summarize.NO_FACTS not in fake.prompts[-1]


def test_summarize_rejects_bad_input(store):
    with pytest.raises(ValueError):
        summarize.summarize_document("sample.docx", store, "medium")
    with pytest.raises(ValueError, match="not indexed"):
        summarize.summarize_document("missing.pdf", store)


# --- compare ----------------------------------------------------------------

def test_compare_gives_each_document_its_own_excerpts(store, monkeypatch):
    fake = FakeLLM(reply="### Comparison\n| a | b |")
    monkeypatch.setattr(llm, "chat", fake)
    result = compare.compare_documents(["sample.docx", "sample.csv"], store, "scores and leave")
    assert set(result.sources) == {"sample.docx", "sample.csv"}
    assert all(result.sources[d] for d in result.sources)              # neither file was crowded out
    assert "===== Document: sample.docx =====" in fake.prompts[0]
    assert "===== Document: sample.csv =====" in fake.prompts[0]
    assert fake.prompts[0].endswith("Compare these documents on: scores and leave")


def test_compare_appends_sources_and_respects_budget(store, monkeypatch):
    monkeypatch.setattr(llm, "chat", FakeLLM(reply="table"))
    monkeypatch.setattr(config, "COMPARE_MAX_CHUNKS", 4)
    result = compare.compare_documents(["sample.docx", "sample.md"], store)
    assert result.topic == compare.DEFAULT_TOPIC
    assert all(len(r) <= 2 for r in result.sources.values())          # 4 chunks split across 2 docs
    assert "### Sources" in result.text
    assert "**sample.md**: [sample.md, section:" in result.text


def test_compare_needs_two_documents(store):
    with pytest.raises(ValueError):
        compare.compare_documents(["sample.docx"], store)

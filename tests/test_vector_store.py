import shutil
from pathlib import Path

import pytest

from assistant.vector_store import VectorStore

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def store(tmp_path):
    """A fresh, empty vector store in a temp folder (never touches ./chroma_db)."""
    return VectorStore(persist_dir=tmp_path / "db", collection_name="test_docs")


@pytest.fixture
def docs(tmp_path):
    """Copy the fixtures into a temp folder so tests can edit files freely."""
    folder = tmp_path / "docs"
    shutil.copytree(FIXTURES, folder)
    return folder


def test_empty_store_returns_nothing(store):
    assert store.retrieve("anything") == []
    assert store.list_documents() == {}


def test_index_folder_and_list(store, docs):
    added = store.index_folder(docs)
    assert added["sample.docx"] > 0
    assert set(store.list_documents()) == {
        "sample.pdf", "sample.docx", "sample.xlsx", "sample.csv", "sample.md", "sample.txt",
    }


def test_unchanged_file_is_skipped(store, docs):
    assert store.add_file(docs / "sample.txt") == 1
    assert store.add_file(docs / "sample.txt") == 0           # same bytes -> skipped
    assert store.add_file(docs / "sample.txt", force=True) == 1


def test_changed_file_replaces_old_chunks(store, docs):
    path = docs / "sample.txt"
    store.add_file(path)
    path.write_text("Completely new content about bananas.")
    assert store.add_file(path) == 1
    assert store.list_documents()["sample.txt"] == 1         # replaced, not duplicated
    [top] = store.retrieve("bananas", k=1)
    assert "bananas" in top.chunk.text


def test_retrieve_finds_the_relevant_chunk_with_citation(store, docs):
    store.index_folder(docs)
    top = store.retrieve("How many days of leave do employees get?", k=3)[0]
    assert top.chunk.source == "sample.docx"
    assert top.chunk.location == "section: Leave Policy"
    assert 0 < top.score <= 1


def test_retrieve_can_be_limited_to_specific_files(store, docs):
    store.index_folder(docs)
    results = store.retrieve("leave days", k=5, sources=["sample.csv", "sample.txt"])
    assert results and {r.chunk.source for r in results} <= {"sample.csv", "sample.txt"}


def test_get_document_chunks_in_order(store, docs):
    store.index_folder(docs)
    chunks = store.get_document_chunks("sample.pdf")
    assert [c.location for c in chunks] == ["page 1", "page 2"]


def test_delete_document(store, docs):
    store.index_folder(docs)
    store.delete_document("sample.pdf")
    assert "sample.pdf" not in store.list_documents()
    assert all(r.chunk.source != "sample.pdf" for r in store.retrieve("revenue risks", k=10))


def test_store_persists_between_sessions(tmp_path, docs):
    VectorStore(persist_dir=tmp_path / "db").add_file(docs / "sample.md")
    reopened = VectorStore(persist_dir=tmp_path / "db")
    assert reopened.list_documents() == {"sample.md": 3}


def test_changing_index_version_triggers_reindex(store, docs, monkeypatch):
    import config
    store.add_file(docs / "sample.txt")
    assert store.add_file(docs / "sample.txt") == 0
    monkeypatch.setattr(config, "INDEX_VERSION", config.INDEX_VERSION + 1)
    assert store.add_file(docs / "sample.txt") == 1

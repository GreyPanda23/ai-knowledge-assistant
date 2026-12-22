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
    added, errors = store.index_folder(docs)
    assert added["sample.docx"] > 0 and not errors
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


def test_file_without_text_raises_instead_of_silently_skipping(store, tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from make_fixtures import make_pdf
    make_pdf(tmp_path / "scanned.pdf", [""])
    with pytest.raises(ValueError, match="no readable text"):
        store.add_file(tmp_path / "scanned.pdf")


def test_unreadable_update_keeps_previous_version(store, docs):
    path = docs / "sample.docx"
    store.add_file(path)
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        store.add_file(path)
    assert store.list_documents()["sample.docx"] > 0      # old chunks still searchable


def test_index_folder_reports_bad_files_and_continues(store, docs):
    (docs / "broken.docx").write_bytes(b"nope")
    (docs / "~$sample.docx").write_bytes(b"lock file")
    added, errors = store.index_folder(docs)
    assert "broken.docx" in errors and "~$sample.docx" not in errors
    assert added["sample.txt"] == 1                       # other files still indexed


def test_tokenize_lowercases_and_strips_plurals():
    from assistant.vector_store import tokenize
    assert tokenize("Plants and Sales grew 12.9% in Q4") == ["plant", "and", "sale", "grew", "12.9", "in", "q4"]
    assert tokenize("Business class") == ["business", "class"]   # "-ss" words keep their s


def test_hybrid_search_finds_keyword_matches(tmp_path, docs):
    store = VectorStore(persist_dir=tmp_path / "hybrid", collection_name="test_docs", hybrid=True)
    store.index_folder(docs)
    results = store.retrieve("Ben score", k=3)
    assert results[0].chunk.source == "sample.csv"
    assert all(-1 <= r.score <= 1 for r in results)               # still cosine similarity
    assert {r.chunk.source for r in store.retrieve("Ben score", k=3, sources=["sample.md"])} == {"sample.md"}


def test_each_embedding_model_gets_its_own_index(tmp_path, docs):
    from assistant.vector_store import Embedding
    a = VectorStore(persist_dir=tmp_path / "db", collection_name="test_docs")
    a.add_file(docs / "sample.txt")
    b = VectorStore(persist_dir=tmp_path / "db", collection_name="test_docs",
                    embedding=Embedding("all-MiniLM-L6-v2"))
    assert b.list_documents() == {}                                # different model -> empty, never mixed
    b.add_file(docs / "sample.md")
    assert a.collection.name in b.drop_other_collections()
    assert b.list_documents() == {"sample.md": 3}


def test_reranker_reorders_candidates(tmp_path, docs, monkeypatch):
    import assistant.vector_store as vs

    class FakeCrossEncoder:
        def predict(self, pairs):   # pretend the Markdown chunks are the most relevant
            return [1.0 if "Goals" in text or "Risks" in text else 0.0 for _, text in pairs]

    monkeypatch.setattr(vs, "get_reranker", lambda model: FakeCrossEncoder())
    store = VectorStore(persist_dir=tmp_path / "rr", collection_name="test_docs", reranker="fake-model")
    store.index_folder(docs)
    top = store.retrieve("How many days of leave?", k=2)
    assert [r.chunk.source for r in top] == ["sample.md", "sample.md"]   # re-ranker overrode vector order


# --- In-memory libraries for visitors of the hosted app ---

def test_in_memory_libraries_are_separate(docs):
    import uuid
    a = VectorStore(collection_name=f"test-{uuid.uuid4().hex[:12]}", in_memory=True)
    b = VectorStore(collection_name=f"test-{uuid.uuid4().hex[:12]}", in_memory=True)
    a.index_folder(docs)
    assert a.list_documents() and not b.list_documents()
    assert not b.retrieve("leave days")
    with pytest.raises(RuntimeError):        # in memory, "other collections" are other visitors' libraries
        a.drop_other_collections()
    a.drop()
    names = [c if isinstance(c, str) else c.name for c in b.client.list_collections()]
    assert a.collection.name not in names and b.collection.name in names   # only a's library is gone


def test_unused_libraries_are_deleted(monkeypatch, docs):
    from assistant.libraries import PrivateLibraries
    libraries = PrivateLibraries()
    alice, alice_store, expired = libraries.get(None)
    assert not expired and alice.startswith("visitor-")
    alice_store.index_folder(docs)
    assert libraries.get(alice)[1] is alice_store               # the same visitor gets the same library back
    libraries.make_idle(alice)
    bob, _, _ = libraries.get(None)                             # another visit clears unused ones
    assert alice not in libraries and bob in libraries
    new_name, new_store, expired = libraries.get(alice)
    assert expired and new_name != alice and not new_store.list_documents()

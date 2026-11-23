import pytest

from assistant.chunking import chunk_sections, split_text
from assistant.loaders import Section


def test_short_text_is_one_chunk():
    assert split_text("hello world", size=100, overlap=10) == ["hello world"]


def test_empty_text_gives_no_chunks():
    assert split_text("   ", size=100, overlap=10) == []


def test_long_text_respects_size_and_overlaps():
    text = " ".join(f"word{i}" for i in range(500))   # about 3,900 characters
    chunks = split_text(text, size=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    # Neighbouring chunks share some words (the overlap).
    for a, b in zip(chunks, chunks[1:]):
        assert set(a.split()[-5:]) & set(b.split()[:20])
    # Nothing is lost: every word appears in some chunk.
    joined = " ".join(chunks)
    assert all(f"word{i}" in joined for i in range(500))


def test_chunks_do_not_cut_words():
    text = " ".join(f"word{i}" for i in range(500))
    for chunk in split_text(text, size=300, overlap=50):
        for token in chunk.split():
            assert token.startswith("word") and token[4:].isdigit()


def test_prefers_sentence_boundaries():
    text = ("This is a sentence. " * 60).strip()
    for chunk in split_text(text, size=200, overlap=40)[:-1]:
        assert chunk.endswith(".")


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("abc", size=10, overlap=10)


def test_chunk_sections_keeps_metadata_and_numbers_per_file():
    sections = [
        Section("a " * 400, "one.pdf", "page 1"),
        Section("short", "one.pdf", "page 2"),
        Section("other", "two.txt", "full text"),
    ]
    chunks = chunk_sections(sections, size=300, overlap=50)
    one = [c for c in chunks if c.source == "one.pdf"]
    assert [c.chunk_index for c in one] == list(range(len(one)))
    assert one[-1].location == "page 2"
    two = [c for c in chunks if c.source == "two.txt"]
    assert two[0].id == "two.txt::0"
    assert two[0].citation == "[two.txt, full text]"

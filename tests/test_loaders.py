from pathlib import Path

import pytest

from assistant.loaders import UnsupportedFileError, load_file, load_folder

FIXTURES = Path(__file__).parent / "fixtures"


def test_pdf_one_section_per_page():
    sections = load_file(FIXTURES / "sample.pdf")
    assert [s.location for s in sections] == ["page 1", "page 2"]
    assert "revenue" in sections[0].text
    assert all(s.source == "sample.pdf" for s in sections)


def test_docx_splits_on_headings_and_keeps_tables():
    sections = load_file(FIXTURES / "sample.docx")
    by_location = {s.location: s.text for s in sections}
    assert "Intro paragraph" in by_location["section: Test Handbook"]
    assert "25 days" in by_location["section: Leave Policy"]
    assert "Phone | AED 200" in by_location["section: Allowances"]


def test_xlsx_labels_rows_with_headers_and_skips_empty_sheets():
    sections = load_file(FIXTURES / "sample.xlsx")
    assert len(sections) == 1
    assert sections[0].location == "sheet 'Sales', rows 2-4"
    assert "Region: KSA | Revenue: 20" in sections[0].text


def test_csv():
    [section] = load_file(FIXTURES / "sample.csv")
    assert section.location == "rows 2-3"
    assert "Name: Ben | Score: 85" in section.text


def test_markdown_splits_on_headings():
    sections = load_file(FIXTURES / "sample.md")
    assert [s.location for s in sections] == [
        "section: start of document", "section: Goals", "section: Risks",
    ]


def test_txt():
    [section] = load_file(FIXTURES / "sample.txt")
    assert section.location == "full text"


def test_unsupported_type(tmp_path):
    bad = tmp_path / "image.png"
    bad.write_bytes(b"x")
    with pytest.raises(UnsupportedFileError):
        load_file(bad)


def test_load_folder_skips_ignored_and_unsupported(tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    (tmp_path / "eval_questions.md").write_text("# answers")
    (tmp_path / "photo.png").write_bytes(b"x")
    sections = load_folder(tmp_path)
    assert [s.source for s in sections] == ["notes.txt"]


def test_heading_without_text_joins_next_section(tmp_path):
    # A title-only chunk carries no facts and tempted the model to invent some, so it's merged.
    from docx import Document
    doc = Document()
    doc.add_heading("Company Handbook", level=0)
    doc.add_heading("Leave", level=1)
    doc.add_paragraph("30 days.")
    doc.save(tmp_path / "h.docx")
    [section] = load_file(tmp_path / "h.docx")
    assert section.location == "section: Leave"
    assert section.text.startswith("Company Handbook")

    (tmp_path / "n.md").write_text("# Meeting\n\n## Decisions\n- Ship it.\n")
    [md] = load_file(tmp_path / "n.md")
    assert md.location == "section: Decisions"
    assert "# Meeting" in md.text


def test_corrupt_file_gives_a_clear_error(tmp_path):
    from assistant.loaders import UnreadableFileError
    bad = tmp_path / "broken.docx"
    bad.write_bytes(b"not really a docx")
    with pytest.raises(UnreadableFileError, match="broken.docx: couldn't read"):
        load_file(bad)


def test_hidden_and_office_lock_files_are_skipped(tmp_path):
    from assistant.loaders import is_indexable
    for name in ["~$contract.docx", ".notes.txt", "eval_questions.md", "photo.png"]:
        (tmp_path / name).write_text("x")
        assert not is_indexable(tmp_path / name), name
    (tmp_path / "real.txt").write_text("x")
    assert is_indexable(tmp_path / "real.txt")


def test_non_utf8_text_keeps_accents(tmp_path):
    (tmp_path / "old.txt").write_bytes("café résumé".encode("cp1252"))
    [section] = load_file(tmp_path / "old.txt")
    assert section.text == "café résumé"


def test_markdown_trailing_heading_without_text_is_dropped(tmp_path):
    (tmp_path / "t.md").write_text("Body text.\n\n## Empty at end\n")
    sections = load_file(tmp_path / "t.md")
    assert [s.location for s in sections] == ["section: start of document"]

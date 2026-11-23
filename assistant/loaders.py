"""Step 1 of RAG: read files into plain text with location info.

Every loader returns a list of Sections. A Section is a piece of text plus
*where it came from* (file name + page / heading / sheet rows), so every
answer can later cite exactly where it came from.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import openpyxl
import pandas as pd
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

import config


@dataclass
class Section:
    text: str
    source: str     # file name, e.g. "report.pdf"
    location: str   # human-readable position, e.g. "page 4" or "section: Leave Policy"


class UnsupportedFileError(ValueError):
    pass


class UnreadableFileError(ValueError):
    """The file type is supported but its contents couldn't be read (corrupt, encrypted, ...)."""


def is_indexable(path: Path) -> bool:
    """Supported type, not on the ignore list, and not a hidden or temporary file.

    Word/Excel create "~$name.docx" lock files while a document is open; they aren't real documents.
    """
    return (path.is_file()
            and path.suffix.lower() in config.SUPPORTED_EXTENSIONS
            and path.name not in config.IGNORE_FILES
            and not path.name.startswith((".", "~$")))


def load_file(path: str | Path) -> list[Section]:
    """Read any supported file and return its non-empty sections."""
    path = Path(path)
    ext = path.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise UnsupportedFileError(
            f"{path.name}: unsupported type '{ext}'. "
            f"Supported: {', '.join(sorted(config.SUPPORTED_EXTENSIONS))}"
        )
    try:
        sections = loader(path)
    except Exception as e:   # corrupt zip, encrypted PDF, bad CSV, ...
        raise UnreadableFileError(f"{path.name}: couldn't read this file ({type(e).__name__}: {e})") from e
    return [s for s in sections if s.text.strip()]


def load_folder(folder: str | Path) -> list[Section]:
    """Load every supported file in a folder (not recursive)."""
    sections: list[Section] = []
    for path in sorted(Path(folder).iterdir()):
        if is_indexable(path):
            sections.extend(load_file(path))
    return sections


# --- PDF: one section per page --------------------------------------------

def _load_pdf(path: Path) -> list[Section]:
    reader = PdfReader(path)
    return [
        Section(page.extract_text() or "", path.name, f"page {i}")
        for i, page in enumerate(reader.pages, start=1)
    ]


# --- Word: one section per heading ----------------------------------------

def _load_docx(path: Path) -> list[Section]:
    doc = Document(path)
    sections: list[Section] = []
    heading = "start of document"
    lines: list[str] = []

    def flush():
        # A heading with no text under it (e.g. the document title) isn't flushed on its own:
        # it stays in `lines` and becomes part of the next section. Tiny chunks with no facts
        # tempt the model to fill the gap from memory.
        if lines and lines != [heading]:
            sections.append(Section("\n".join(lines), path.name, f"section: {heading}"))
            lines.clear()

    # Walk paragraphs and tables in document order (doc.paragraphs alone skips tables).
    for block in doc.element.body.iterchildren():
        if block.tag.endswith("}p"):
            para = Paragraph(block, doc)
            text = para.text.strip()
            if not text:
                continue
            style = para.style.name if para.style is not None else ""
            if style.startswith("Heading") or style == "Title":
                flush()
                heading = text
            lines.append(text)  # keep the heading in the text so the chunk has context
        elif block.tag.endswith("}tbl"):
            for row in Table(block, doc).rows:
                lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    flush()
    return sections


# --- Excel / CSV: blocks of rows, each row labelled with its headers -------

def _rows_to_sections(rows: list[list], source: str, where: str) -> list[Section]:
    """Turn a table into sections of `config.ROWS_PER_SECTION` rows.

    Each row is written as "Header: value | Header: value" so a chunk still
    makes sense on its own, without the header row next to it.
    """
    rows = [r for r in rows if any(v not in (None, "") for v in r)]
    if not rows:
        return []
    headers = [str(h) if h not in (None, "") else f"Column {i + 1}" for i, h in enumerate(rows[0])]
    sections = []
    for start in range(1, len(rows), config.ROWS_PER_SECTION):
        block = rows[start:start + config.ROWS_PER_SECTION]
        lines = [
            " | ".join(f"{h}: {v}" for h, v in zip(headers, row) if v not in (None, ""))
            for row in block
        ]
        # Spreadsheet row numbers: header is row 1, so data starts at row 2.
        first, last = start + 1, start + len(block)
        sections.append(Section("\n".join(lines), source, f"{where}rows {first}-{last}"))
    return sections


def _load_xlsx(path: Path) -> list[Section]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)  # data_only: formula results, not formulas
    sections = []
    for ws in wb.worksheets:
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        sections.extend(_rows_to_sections(rows, path.name, f"sheet '{ws.title}', "))
    wb.close()
    return sections


def _load_csv(path: Path) -> list[Section]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = [list(df.columns)] + df.values.tolist()
    return _rows_to_sections(rows, path.name, "")


# --- Text / Markdown ------------------------------------------------------

def _read_text(path: Path) -> str:
    """Read UTF-8, falling back to Windows-1252 (common for older notes) instead of garbling accents."""
    data = path.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _load_txt(path: Path) -> list[Section]:
    return [Section(_read_text(path), path.name, "full text")]


def _load_md(path: Path) -> list[Section]:
    """Split Markdown on headings (#, ##, ...) so citations can name the heading."""
    sections = []
    heading = "start of document"
    lines: list[str] = []
    def has_body(lines: list[str]) -> bool:
        return any(l.strip() and not re.match(r"^#{1,6}\s", l) for l in lines)

    for line in _read_text(path).splitlines():
        match = re.match(r"^#{1,6}\s+(.*)", line)
        if match:
            if has_body(lines):   # same rule as Word: a heading with no text joins the next section
                sections.append(Section("\n".join(lines).strip(), path.name, f"section: {heading}"))
                lines = []
            heading = match.group(1).strip()
        lines.append(line)
    if has_body(lines):
        sections.append(Section("\n".join(lines).strip(), path.name, f"section: {heading}"))
    return sections


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".xlsx": _load_xlsx,
    ".csv": _load_csv,
    ".txt": _load_txt,
    ".md": _load_md,
}

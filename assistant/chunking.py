"""Step 2 of RAG: split sections into overlapping chunks.

Why chunk at all?
- Search is more precise on small pieces: a 1,000-character chunk about
  "leave policy" matches a leave question far better than a whole handbook.
- The LLM can only read about 8k tokens at once, so we send a few relevant
  chunks instead of whole files.

Why overlap? If a sentence falls on a chunk boundary, the overlap makes sure
it appears complete in at least one chunk.
"""

from dataclasses import dataclass

import config
from assistant.loaders import Section


@dataclass
class Chunk:
    text: str
    source: str
    location: str
    chunk_index: int   # position of this chunk within its file

    @property
    def id(self) -> str:
        return f"{self.source}::{self.chunk_index}"

    @property
    def citation(self) -> str:
        return f"[{self.source}, {self.location}]"


def split_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split text into pieces of about `size` characters, sharing `overlap` characters.

    Cuts are moved back to a paragraph, sentence or word boundary where possible,
    so chunks don't end mid-word.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Look for the nicest break point in the second half of the window.
            window = text[start + size // 2:end]
            for sep in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(sep)
                if cut != -1:
                    end = start + size // 2 + cut + len(sep)
                    break
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        # Step back by `overlap`, then forward to the next space so we start on a whole word.
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return [p for p in pieces if p]


def chunk_sections(sections: list[Section], size: int = config.CHUNK_SIZE,
                   overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    """Split every section into chunks, keeping source + location on each one."""
    chunks: list[Chunk] = []
    counters: dict[str, int] = {}   # chunk_index restarts at 0 for each file
    for section in sections:
        for piece in split_text(section.text, size, overlap):
            index = counters.get(section.source, 0)
            chunks.append(Chunk(piece, section.source, section.location, index))
            counters[section.source] = index + 1
    return chunks

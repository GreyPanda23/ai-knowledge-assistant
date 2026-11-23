"""Step 1 of RAG: read files into plain text with location info.

Each loader returns a list of "sections" like:
    {"text": "...", "source": "report.pdf", "location": "page 4"}
so every answer can later cite exactly where it came from.

Implemented in Phase 2.
"""

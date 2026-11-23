"""Step 2 of RAG: split long sections into overlapping chunks.

Small chunks make search precise; overlap stops a sentence being cut in half
at a chunk boundary. Each chunk keeps its source + location metadata.

Implemented in Phase 2.
"""

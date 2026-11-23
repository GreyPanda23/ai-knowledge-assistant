"""Summarise a whole document.

Uses map-reduce: summarise each chunk, then combine the partial summaries.
This keeps every LLM call inside the model's context window.

Implemented in Phase 5.
"""

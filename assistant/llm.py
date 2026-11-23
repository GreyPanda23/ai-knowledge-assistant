"""Thin wrapper around the local Ollama model.

Keeps all LLM calls in one place so the model can be swapped via config.py.
Also checks that Ollama is running and the model is downloaded.

Implemented in Phase 4.
"""

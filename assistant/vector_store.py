"""Step 3 of RAG: embed chunks and store/search them in ChromaDB.

- add_document(): embed chunks and save them (skips unchanged files via hash)
- retrieve(query, k, filenames=None): return the most similar chunks
- list_documents() / delete_document()

Implemented in Phase 3.
"""

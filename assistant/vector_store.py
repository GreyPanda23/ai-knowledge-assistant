"""Step 3 of RAG: embed chunks and store/search them in ChromaDB.

How semantic search works:
1. An embedding model turns text into a list of 384 numbers (a vector).
   Texts with similar *meaning* get vectors that point in similar directions,
   even when they share no words ("annual leave" vs "holiday allowance").
2. We store one vector per chunk in ChromaDB, a local vector database.
3. To search, we embed the question the same way and ask ChromaDB for the
   chunks whose vectors are closest (cosine similarity).

Try it from the terminal:
    .venv/bin/python -m assistant.vector_store "how many days of leave?"
"""

import hashlib
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

import config
from assistant.chunking import Chunk, chunk_sections
from assistant.loaders import is_indexable, load_file


@dataclass
class SearchResult:
    chunk: Chunk
    score: float   # cosine similarity: 1.0 = same meaning, around 0 = unrelated


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Load the embedding model once and reuse it (loading takes a few seconds)."""
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    # normalize_embeddings=True makes vectors unit length, which is what cosine similarity expects.
    return get_embedder().encode(texts, normalize_embeddings=True).tolist()


def file_hash(path: str | Path) -> str:
    """Fingerprint of a file's bytes, used to skip re-indexing unchanged files."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class VectorStore:
    def __init__(self, persist_dir: str | Path = config.CHROMA_DIR,
                 collection_name: str = config.COLLECTION_NAME):
        # Telemetry off: nothing about your documents or usage leaves the machine.
        client = chromadb.PersistentClient(
            path=str(persist_dir), settings=Settings(anonymized_telemetry=False)
        )
        self.collection = client.get_or_create_collection(
            collection_name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,   # we embed ourselves with sentence-transformers
        )

    # --- Adding and removing documents -----------------------------------

    def add_file(self, path: str | Path, force: bool = False) -> int:
        """Index one file. Returns the number of chunks added (0 if unchanged).

        Documents are keyed by file name, so re-adding an edited file replaces
        its old chunks instead of duplicating them. Raises ValueError (or a subclass)
        if the file can't be read or contains no text.
        """
        path = Path(path)
        digest = file_hash(path)
        existing = self.collection.get(where={"source": path.name}, limit=1, include=["metadatas"])
        if existing["ids"] and not force:
            meta = existing["metadatas"][0]
            # Skip only if the file AND the indexing logic are unchanged.
            if meta.get("file_hash") == digest and meta.get("index_version") == config.INDEX_VERSION:
                return 0
        chunks = chunk_sections(load_file(path))   # read before deleting, so a bad file keeps the old version
        if not chunks:
            raise ValueError(f"{path.name}: no readable text found. If it's a scanned PDF or image, "
                             "it needs OCR first (not supported yet).")
        self.delete_document(path.name)
        self.collection.add(
            ids=[c.id for c in chunks],
            embeddings=embed([c.text for c in chunks]),
            documents=[c.text for c in chunks],
            metadatas=[
                {"source": c.source, "location": c.location,
                 "chunk_index": c.chunk_index, "file_hash": digest,
                 "index_version": config.INDEX_VERSION}
                for c in chunks
            ],
        )
        return len(chunks)

    def index_folder(self, folder: str | Path | None = None) -> tuple[dict[str, int], dict[str, str]]:
        """Index every supported file in a folder (default: samples/).

        Returns ({file name: chunks added}, {file name: error message}). One bad
        file is reported instead of stopping the rest.
        """
        added, errors = {}, {}
        for path in sorted(Path(folder or config.SAMPLES_DIR).iterdir()):
            if is_indexable(path):
                try:
                    added[path.name] = self.add_file(path)
                except ValueError as e:
                    errors[path.name] = str(e)
        return added, errors

    def delete_document(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    # --- Reading ----------------------------------------------------------

    def list_documents(self) -> dict[str, int]:
        """Return {file name: number of chunks} for everything indexed."""
        counts: dict[str, int] = {}
        for meta in self.collection.get(include=["metadatas"])["metadatas"]:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return dict(sorted(counts.items()))

    def get_document_chunks(self, source: str) -> list[Chunk]:
        """All chunks of one file in reading order (used for summarising)."""
        data = self.collection.get(where={"source": source}, include=["documents", "metadatas"])
        chunks = [_to_chunk(doc, meta) for doc, meta in zip(data["documents"], data["metadatas"])]
        return sorted(chunks, key=lambda c: c.chunk_index)

    def retrieve(self, query: str, k: int = config.TOP_K,
                 sources: list[str] | None = None) -> list[SearchResult]:
        """Find the k chunks most similar in meaning to the query.

        `sources` restricts the search to specific files, e.g. ["report.pdf"].
        """
        total = self.collection.count()
        if total == 0 or not query.strip():
            return []
        where = {"source": {"$in": sources}} if sources else None
        result = self.collection.query(
            query_embeddings=embed([query]),
            n_results=min(k, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchResult(_to_chunk(doc, meta), score=round(1 - dist, 3))  # cosine distance -> similarity
            for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
        ]


def _to_chunk(text: str, meta: dict) -> Chunk:
    return Chunk(text, meta["source"], meta["location"], meta["chunk_index"])


if __name__ == "__main__":
    store = VectorStore()
    added, errors = store.index_folder()
    print("Indexed:", {name: n for name, n in added.items() if n} or "nothing new (all files unchanged)")
    for error in errors.values():
        print("Skipped:", error)
    question = " ".join(sys.argv[1:]) or "How many days of annual leave do employees get?"
    print(f"\nQuery: {question}\n")
    for r in store.retrieve(question):
        print(f"  {r.score:.3f}  {r.chunk.citation}\n         {r.chunk.text[:100]!r}")

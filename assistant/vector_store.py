"""Step 3 of RAG: embed chunks and store/search them in ChromaDB.

How semantic search works:
1. An embedding model turns text into a list of numbers (a vector).
   Texts with similar *meaning* get vectors that point in similar directions,
   even when they share no words ("annual leave" vs "holiday allowance").
2. We store one vector per chunk in ChromaDB, a local vector database.
3. To search, we embed the question the same way and ask ChromaDB for the
   chunks whose vectors are closest (cosine similarity).

Hybrid search adds a keyword search (BM25) next to it and merges the two
rankings. Meaning-based search can miss exact words ("plants", "Q4", "Al Noor")
that keyword search catches, and vice versa.

Re-ranking is a second pass: fetch ~20 candidates cheaply, then a cross-encoder
reads the question and each candidate *together* and re-orders them. That's more
precise than comparing two separately made vectors, but too slow to run on every chunk.

Try it from the terminal:
    .venv/bin/python -m assistant.vector_store "how many days of leave?"
"""

import hashlib
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

import config
from assistant.chunking import Chunk, chunk_sections
from assistant.loaders import is_indexable, load_file


@dataclass
class SearchResult:
    chunk: Chunk
    score: float   # cosine similarity: 1.0 = same meaning, around 0 = unrelated


@dataclass(frozen=True)
class Embedding:
    """Which embedding model to use, and the prefixes it was trained with.

    Some search-tuned models expect questions and documents to be marked differently
    (e.g. "query: ..." vs "passage: ..."); leaving the prefix out makes them noticeably worse.
    """
    model: str
    query_prefix: str = ""
    doc_prefix: str = ""


def default_embedding() -> Embedding:
    return Embedding(config.EMBEDDING_MODEL, config.EMBEDDING_QUERY_PREFIX, config.EMBEDDING_DOC_PREFIX)


@lru_cache(maxsize=2)
def get_embedder(model: str) -> SentenceTransformer:
    """Load an embedding model once and reuse it (loading takes a few seconds)."""
    return SentenceTransformer(model)


def embed(texts: list[str], model: str, prefix: str = "") -> list[list[float]]:
    # normalize_embeddings=True makes vectors unit length, which is what cosine similarity expects.
    return get_embedder(model).encode([prefix + t for t in texts], normalize_embeddings=True).tolist()


@lru_cache(maxsize=2)
def get_reranker(model: str) -> CrossEncoder:
    return CrossEncoder(model)


def tokenize(text: str) -> list[str]:
    """Words for keyword search: lowercase, and a crude plural strip so "plants" matches "plant"."""
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())]


def file_hash(path: str | Path) -> str:
    """Fingerprint of a file's bytes, used to skip re-indexing unchanged files."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class VectorStore:
    def __init__(self, persist_dir: str | Path | None = None,
                 collection_name: str | None = None,
                 embedding: Embedding | None = None,
                 hybrid: bool | None = None,
                 reranker: str | None = "default",
                 in_memory: bool = False):
        """in_memory=True keeps the index in memory only, for one visitor of the hosted app: nothing is written to
        disk, and it's gone when the app restarts. All in-memory stores share one space inside the app, so each
        needs its own collection_name, and only the code holding this object can reach its documents."""
        self.in_memory = in_memory
        self.embedding = embedding or default_embedding()
        self.hybrid = config.HYBRID_SEARCH if hybrid is None else hybrid
        self.reranker = config.RERANKER_MODEL if reranker == "default" else reranker   # None = off
        # Vectors from different embedding models can't be mixed, so each model gets its own
        # collection. Switching models then starts from an empty index (see app's "Rebuild").
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", self.embedding.model).strip("-").lower()
        name = f"{collection_name or config.COLLECTION_NAME}-{slug}"[:60]
        # Telemetry off: nothing about your documents or usage leaves the machine.
        settings = Settings(anonymized_telemetry=False)
        if in_memory:
            self.client = chromadb.EphemeralClient(settings=settings)
        else:
            self.client = chromadb.PersistentClient(path=str(persist_dir or config.CHROMA_DIR), settings=settings)
        self.collection = self.client.get_or_create_collection(
            name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,   # we embed ourselves with sentence-transformers
        )
        self._keyword_index = None   # built on first hybrid search, reset whenever documents change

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
            embeddings=embed([c.text for c in chunks], self.embedding.model, self.embedding.doc_prefix),
            documents=[c.text for c in chunks],
            metadatas=[
                {"source": c.source, "location": c.location,
                 "chunk_index": c.chunk_index, "file_hash": digest,
                 "index_version": config.INDEX_VERSION}
                for c in chunks
            ],
        )
        self._keyword_index = None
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
        self._keyword_index = None

    def drop(self) -> None:
        """Delete this whole index (used when a visitor's private library is cleared)."""
        try:
            self.client.delete_collection(self.collection.name)
        except Exception:   # already gone
            pass
        self._keyword_index = None

    def drop_other_collections(self) -> list[str]:
        """Delete indexes built with other embedding models (frees disk space). Returns their names."""
        if self.in_memory:
            # In memory, the other collections are other visitors' libraries, not old indexes.
            raise RuntimeError("drop_other_collections is only for the saved library on disk")
        dropped = []
        for c in self.client.list_collections():
            name = c if isinstance(c, str) else c.name
            if name != self.collection.name:
                self.client.delete_collection(name)
                dropped.append(name)
        return dropped

    # --- Reading ----------------------------------------------------------

    def list_documents(self) -> dict[str, int]:
        """Return {file name: number of chunks} for everything indexed."""
        counts: dict[str, int] = {}
        for meta in self.collection.get(include=["metadatas"])["metadatas"]:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return dict(sorted(counts.items()))

    def chunk_locations(self, source: str) -> list[str]:
        """The location of every chunk of one file, e.g. "sheet 'Sales', rows 2-21" (no text, so it's quick)."""
        return [m["location"] for m in self.collection.get(where={"source": source}, include=["metadatas"])["metadatas"]]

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
        query_vector = embed([query], self.embedding.model, self.embedding.query_prefix)
        # Hybrid search and re-ranking look at a wider pool of candidates, then narrow it down.
        wide = self.hybrid or self.reranker
        pool = min(max(k * 5, config.RERANK_CANDIDATES) if wide else k, total)
        result = self.collection.query(
            query_embeddings=query_vector,
            n_results=pool,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        vector_hits = [
            SearchResult(_to_chunk(doc, meta), score=round(1 - dist, 3))  # cosine distance -> similarity
            for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
        ]
        candidates = vector_hits
        if self.hybrid:
            candidates = self._fuse(query, np.array(query_vector[0]), vector_hits, pool, sources, pool)
        if self.reranker:
            candidates = self._rerank(query, candidates)
        return candidates[:k]

    def _rerank(self, query: str, candidates: list[SearchResult]) -> list[SearchResult]:
        """Re-order candidates by a cross-encoder's relevance score (best first)."""
        if len(candidates) < 2:
            return candidates
        scores = get_reranker(self.reranker).predict([(query, r.chunk.text) for r in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        # The reported score stays cosine similarity, so MIN_SCORE and the UI mean the same thing.
        return [candidates[i] for i in order]

    # --- Hybrid search ----------------------------------------------------

    def _keyword_search(self, query: str, sources: list[str] | None, n: int) -> list[str]:
        """Chunk ids ranked by BM25 keyword score (only chunks that share at least one word)."""
        if self._keyword_index is None:
            data = self.collection.get(include=["documents", "metadatas"])
            self._keyword_index = (data["ids"], [m["source"] for m in data["metadatas"]],
                                   BM25Okapi([tokenize(d) for d in data["documents"]]))
        ids, chunk_sources, bm25 = self._keyword_index
        scores = bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(ids)), key=lambda i: -scores[i])
        return [ids[i] for i in ranked
                if scores[i] > 0 and (not sources or chunk_sources[i] in sources)][:n]

    def _fuse(self, query: str, query_vector: np.ndarray, vector_hits: list[SearchResult],
              k: int, sources: list[str] | None, pool: int) -> list[SearchResult]:
        """Merge vector and keyword rankings with Reciprocal Rank Fusion (RRF).

        RRF only uses each result's *position* in each list (1/(60 + rank)), so the two
        very different score scales never need to be compared directly.
        """
        rrf: dict[str, float] = {}
        by_id = {r.chunk.id: r for r in vector_hits}
        for rank, r in enumerate(vector_hits):
            rrf[r.chunk.id] = 1 / (60 + rank)
        keyword_ids = self._keyword_search(query, sources, pool)
        for rank, chunk_id in enumerate(keyword_ids):
            rrf[chunk_id] = rrf.get(chunk_id, 0) + 1 / (60 + rank)

        top = sorted(rrf, key=lambda i: -rrf[i])[:k]
        missing = [i for i in top if i not in by_id]   # found only by keywords: fetch text + similarity
        if missing:
            data = self.collection.get(ids=missing, include=["documents", "metadatas", "embeddings"])
            for chunk_id, doc, meta, vec in zip(data["ids"], data["documents"], data["metadatas"], data["embeddings"]):
                by_id[chunk_id] = SearchResult(_to_chunk(doc, meta), round(float(np.dot(query_vector, vec)), 3))
        # The reported score stays cosine similarity, so MIN_SCORE and the UI mean the same thing.
        return [by_id[i] for i in top]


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

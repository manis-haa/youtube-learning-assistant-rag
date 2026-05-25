"""FAISS vector store utilities."""

from dataclasses import dataclass

import faiss

from src.embeddings import embed_texts


@dataclass
class SearchResult:
    chunk: str
    score: float
    rank: int


@dataclass
class VectorStore:
    index: faiss.Index
    chunks: list[str]
    model: object


def build_index(model, chunks: list[str]) -> VectorStore:
    """Build a FAISS index from transcript chunks."""
    if not chunks:
        raise ValueError("Cannot build an index without transcript chunks.")

    embeddings = embed_texts(model, chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return VectorStore(index=index, chunks=chunks, model=model)


def search_index(vector_store: VectorStore, query: str, top_k: int = 5) -> list[SearchResult]:
    """Search the FAISS index for relevant chunks."""
    if not query.strip():
        return []

    query_embedding = embed_texts(vector_store.model, [query])
    scores, indexes = vector_store.index.search(
        query_embedding,
        min(top_k, len(vector_store.chunks)),
    )

    results = []
    for rank, (score, index_id) in enumerate(zip(scores[0], indexes[0]), start=1):
        if index_id == -1:
            continue
        results.append(
            SearchResult(
                chunk=vector_store.chunks[index_id],
                score=float(score),
                rank=rank,
            )
        )

    return results

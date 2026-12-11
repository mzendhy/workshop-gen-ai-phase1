from __future__ import annotations
from typing import Any
from src.indexer import embed_texts, get_chroma_collection


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Mencari chunks paling relevan berdasarkan pertanyaan pengguna."""
    collection = get_chroma_collection()
    total_docs = collection.count()
    if total_docs == 0:
        return []

    query_embedding = embed_texts([query])[0]
    n_results = min(top_k, total_docs)

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }

    if source_filter and source_filter != "All Documents":
        query_kwargs["where"] = {"source": source_filter}

    results = collection.query(**query_kwargs)

    retrieved: list[dict[str, Any]] = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for idx, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
        # Chroma cosine distance berada di rentang [0, 2]; konversi ke skor kemiripan
        similarity = round(max(0.0, 1.0 - dist), 4)
        retrieved.append({
            "rank": idx,
            "text": doc,
            "source": meta.get("source", "Unknown"),
            "page": meta.get("page", 1),
            "similarity": similarity,
        })

    return retrieved

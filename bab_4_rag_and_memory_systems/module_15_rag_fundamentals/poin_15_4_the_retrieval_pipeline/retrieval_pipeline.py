import os
import chromadb
from openai import OpenAI
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Menggunakan OpenRouter sesuai konfigurasi .env
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY"),
)

# Helper embedding (diambil dari poin 15.3 agar file ini bisa jalan mandiri)
def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> list[list[float]]:
    response = client.embeddings.create(model=model, input=texts)
    return [e.embedding for e in sorted(response.data, key=lambda x: x.index)]

@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict

class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """
    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        if self._collection.count() == 0:
            return []

        q_embedding = embed_texts([query])[0]

        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)

        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(similarity, 4),
                metadata=meta,
            ))

        return sorted(chunks, key=lambda c: c.score, reverse=True)

# ── Contoh Pengujian (Testing) ─────────────────────────────────────────────
if __name__ == "__main__":
    # Buat client ChromaDB in-memory untuk testing poin 15.4
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(
        name="test_retrieval",
        metadata={"hnsw:space": "cosine"}
    )

    # Tambahkan dummy data hasil indexing
    sample_docs = [
        "RAG retrieves external documents at inference time to ground LLM answers.",
        "Chunking splits long documents into smaller pieces with overlap.",
        "ChromaDB stores vector embeddings for fast semantic similarity search."
    ]
    collection.add(
        ids=["doc1_c0", "doc2_c0", "doc3_c0"],
        documents=sample_docs,
        embeddings=embed_texts(sample_docs),
        metadatas=[
            {"doc_id": "rag_guide", "chunk_index": 0, "topic": "architecture"},
            {"doc_id": "chunk_guide", "chunk_index": 0, "topic": "preprocessing"},
            {"doc_id": "db_guide", "chunk_index": 0, "topic": "storage"},
        ]
    )

    # Jalankan Retriever
    retriever = RAGRetriever(collection)
    query = "How does RAG prevent hallucination?"
    print(f"Query: '{query}'\n")

    results = retriever.retrieve(query, k=2)
    for res in results:
        print(f"[Score: {res.score}] ({res.doc_id} - chunk {res.chunk_index}): {res.text}")

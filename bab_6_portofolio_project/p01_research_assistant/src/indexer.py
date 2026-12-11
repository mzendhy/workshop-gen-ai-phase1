from __future__ import annotations
import os
from pathlib import Path
from typing import Any
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

# Muat .env dari root proyek p01_research_assistant
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

CHROMA_DIR = str(PROJECT_ROOT / "data" / "chroma_db")
COLLECTION_NAME = "research_docs"


def get_openrouter_client() -> OpenAI:
    """Membuat instance klien OpenAI yang diarahkan ke OpenRouter."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY belum diatur di file .env")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def get_chroma_collection() -> chromadb.Collection:
    """Membuka atau membuat collection ChromaDB lokal."""
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def embed_texts(texts: list[str], batch_size: int = 50) -> list[list[float]]:
    """Menghasilkan vektor embedding melalui OpenRouter."""
    client = get_openrouter_client()
    model = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model=model,
            input=batch,
        )
        all_embeddings.extend([item.embedding for item in response.data])

    return all_embeddings


def index_chunks(chunks: list[dict[str, Any]]) -> int:
    """Menyimpan chunks beserta embedding dan metadatanya ke ChromaDB."""
    if not chunks:
        return 0

    collection = get_chroma_collection()
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    ids = [c["id"] for c in chunks]
    metadatas = [
        {
            "source": c["source"],
            "page": c["page"],
            "chunk_index": c["chunk_index"],
        }
        for c in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )
    return len(chunks)


def get_indexed_sources() -> list[str]:
    """Mengambil daftar nama file unik yang sudah tersimpan di database."""
    collection = get_chroma_collection()
    if collection.count() == 0:
        return []
    results = collection.get(include=["metadatas"])
    sources = {m["source"] for m in results["metadatas"] if m and "source" in m}
    return sorted(sources)


def clear_index() -> None:
    """Menghapus seluruh isi collection dan membuatnya ulang dalam keadaan kosong."""
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

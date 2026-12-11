import streamlit as st
import chromadb
from utils.clients import get_openrouter_client

@st.cache_resource
def get_vector_store():
    client = chromadb.Client()
    return client.get_or_create_collection(
        "multipage_docs", metadata={"hnsw:space": "cosine"}
    )

def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

def embed(texts: list[str]) -> list[list[float]]:
    client = get_openrouter_client()
    resp = client.embeddings.create(model="openai/text-embedding-3-small", input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]

def index_document(text: str, filename: str, doc_id: str) -> int:
    collection = get_vector_store()
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed(chunks)
    collection.add(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)

def retrieve(query: str, k: int = 4) -> list[str]:
    collection = get_vector_store()
    if collection.count() == 0:
        return []
    q_emb = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas"],
    )
    return results["documents"][0]

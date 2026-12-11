# Correct use of @st.cache_resource and @st.cache_data
import json
import time
from pathlib import Path
import chromadb
import streamlit as st

st.set_page_config(page_title="Performance Patterns", page_icon="⚡")
st.title("⚡ Streamlit Performance Patterns")

# @st.cache_resource: for objects that are NOT serialisable
# (API clients, DB connections, loaded models)
# Created once per server process, shared across all sessions
@st.cache_resource
def get_vector_store(persist_dir: str = "./chroma_cache_demo"):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})

# @st.cache_data: for serialisable data (DataFrames, dicts, lists)
# Cached per unique set of arguments, per session
@st.cache_data(ttl=3600)  # expire after 1 hour
def load_benchmark_results(filepath: str) -> list[dict]:
    path = Path(filepath)
    if not path.exists():
        # Buat file dummy otomatis jika belum ada agar tidak FileNotFoundError
        sample_data = [
            {"model": "meta-llama/llama-3.1-70b-instruct", "latency_ms": 420, "score": 0.91},
            {"model": "openai/gpt-4o-mini", "latency_ms": 280, "score": 0.88},
        ]
        path.write_text(json.dumps(sample_data, indent=2), encoding="utf-8")
    with open(path, encoding="utf-8") as f:
        return json.load(f)

# Progress indicators for long operations
def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()
    collection = get_vector_store()

    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name}...")
        time.sleep(0.6)  # Simulasi proses embedding/indexing
        collection.upsert(
            ids=[f"doc_{i}"],
            documents=[text],
            metadatas=[{"filename": name}],
        )
        progress.progress((i + 1) / len(texts), text=f"Indexed {i + 1}/{len(texts)}")

    progress.empty()
    status.empty()
    st.success(f"Indexed {len(texts)} documents. Total in DB: {collection.count()}")

# ── UI Demo untuk menjalankan fungsi di atas ─────────────────────────────────
st.subheader("1. Cached Vector Store (@st.cache_resource)")
collection = get_vector_store()
st.write(f"Collection `{collection.name}` aktif. Jumlah dokumen tersimpan: **{collection.count()}**")

st.subheader("2. Cached Benchmark Data (@st.cache_data)")
results = load_benchmark_results("benchmark_demo.json")
st.json(results)

st.subheader("3. Progress Indicator")
if st.button("Jalankan Simulasi Indexing"):
    sample_texts = [
        "RAG menggabungkan retrieval dan generation.",
        "Streamlit mempermudah pembuatan UI aplikasi AI.",
        "Caching mempercepat loading resource dan data.",
    ]
    sample_files = ["intro_rag.txt", "streamlit_guide.md", "performance.txt"]
    index_with_progress(sample_texts, sample_files)

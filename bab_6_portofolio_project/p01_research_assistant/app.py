from __future__ import annotations
import streamlit as st
from src.ingestion import ingest_file
from src.indexer import index_chunks, get_indexed_sources, clear_index
from src.retriever import retrieve_relevant_chunks
from src.generator import stream_rag_answer
from src.citations import build_citation_list

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 AI Research Assistant (RAG + Citations)")
st.caption("Unggah dokumen penelitian (PDF, TXT, MD) dan ajukan pertanyaan berbasis kutipan sumber terverifikasi.")

# Inisialisasi state percakapan
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR: Manajemen Dokumen & Pengaturan ---
with st.sidebar:
    st.header("📂 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Unggah Dokumen (PDF, TXT, MD)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    col_chunk1, col_chunk2 = st.columns(2)
    with col_chunk1:
        chunk_size = st.number_input("Chunk Size", min_value=300, max_value=2000, value=800, step=100)
    with col_chunk2:
        chunk_overlap = st.number_input("Overlap", min_value=0, max_value=500, value=150, step=50)

    if st.button("📥 Index Dokumen", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Pilih minimal satu file terlebih dahulu.")
        else:
            total_indexed = 0
            with st.spinner("Memproses & membuat embedding dokumen..."):
                for file in uploaded_files:
                    try:
                        chunks = ingest_file(
                            file_bytes=file.read(),
                            filename=file.name,
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                        )
                        count = index_chunks(chunks)
                        total_indexed += count
                    except Exception as e:
                        st.error(f"Gagal memproses {file.name}: {e}")
            if total_indexed > 0:
                st.success(f"Berhasil mengindeks {total_indexed} chunks dari {len(uploaded_files)} file!")
                st.rerun()

    st.divider()

    # Daftar dokumen yang sudah terindeks
    indexed_sources = get_indexed_sources()
    st.subheader(f"📑 Dokumen Terindeks ({len(indexed_sources)})")
    if indexed_sources:
        for src in indexed_sources:
            st.markdown(f"- `{src}`")
    else:
        st.info("Belum ada dokumen di database vektor.")

    if st.button("🗑️ Hapus Semua Index", use_container_width=True):
        clear_index()
        st.session_state.messages = []
        st.success("Database vektor berhasil dikosongkan.")
        st.rerun()

    st.divider()
    st.header("⚙️ Pengaturan Retrieval")

    source_options = ["All Documents"] + indexed_sources
    selected_source = st.selectbox("Filter Dokumen", options=source_options)
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=5)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)

    if st.button("🧹 Bersihkan Riwayat Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- AREA UTAMA: Antarmuka Chat ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("citations"):
            with st.expander(f"🔎 Lihat Sitasi Terpakai ({len(msg['citations'])})"):
                for cit in msg["citations"]:
                    st.markdown(
                        f"**[Source {cit['source_num']}] `{cit['source']}` (Halaman {cit['page']})** — "
                        f"Similarity: `{cit['similarity']}`"
                    )
                    st.caption(cit["excerpt"])
                    st.divider()

user_query = st.chat_input("Tanyakan sesuatu berdasarkan dokumen yang diunggah...")

if user_query:
    if not indexed_sources:
        st.warning("Silakan unggah dan klik **Index Dokumen** di sidebar terlebih dahulu sebelum bertanya.")
    else:
        # Tampilkan & simpan pertanyaan pengguna
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Proses retrieval & streaming jawaban
        with st.chat_message("assistant"):
            with st.spinner("Mencari referensi relevan..."):
                retrieved_chunks = retrieve_relevant_chunks(
                    query=user_query,
                    top_k=top_k,
                    source_filter=selected_source,
                )

            if not retrieved_chunks:
                answer_text = "Tidak ditemukan potongan informasi yang relevan di dalam dokumen terindeks."
                st.markdown(answer_text)
                citations = []
            else:
                history_for_prompt = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                answer_text = st.write_stream(
                    stream_rag_answer(
                        query=user_query,
                        chunks=retrieved_chunks,
                        chat_history=history_for_prompt,
                        temperature=temperature,
                    )
                )
                citations = build_citation_list(answer_text, retrieved_chunks)

                if citations:
                    with st.expander(f"🔎 Lihat Sitasi Terpakai ({len(citations)})"):
                        for cit in citations:
                            st.markdown(
                                f"**[Source {cit['source_num']}] `{cit['source']}` (Halaman {cit['page']})** — "
                                f"Similarity: `{cit['similarity']}`"
                            )
                            st.caption(cit["excerpt"])
                            st.divider()

                with st.expander(f"📄 Semua Konteks yang Diambil (Top {len(retrieved_chunks)})"):
                    for ch in retrieved_chunks:
                        st.markdown(
                            f"**[Source {ch['rank']}] `{ch['source']}` (Halaman {ch['page']})** — "
                            f"Similarity: `{ch['similarity']}`"
                        )
                        st.caption(ch["text"])
                        st.divider()

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer_text,
            "citations": citations,
        })

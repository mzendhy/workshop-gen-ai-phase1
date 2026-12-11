import streamlit as st
from utils.clients import get_openrouter_client
from utils.rag import index_document, retrieve
from components.chat import render_messages, init_session
from components.sidebar import render_model_settings

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
st.title("📚 Chat with Your Documents")

client = get_openrouter_client()
init_session("rag_messages")
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:
    st.session_state.doc_counter = 0

with st.sidebar:
    model, temperature, max_tokens = render_model_settings()
    st.divider()
    st.header("Upload Documents")
    uploaded = st.file_uploader("Upload .txt or .md", type=["txt", "md"], accept_multiple_files=True)
    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {file.name}..."):
                    text = file.read().decode("utf-8", errors="ignore")
                    doc_id = f"doc_{st.session_state.doc_counter}"
                    st.session_state.doc_counter += 1
                    n = index_document(text, file.name, doc_id)
                    st.session_state.indexed_files.append(file.name)
                    st.success(f"{file.name}: {n} chunks indexed")

    k = st.slider("Chunks to retrieve", 1, 8, 4)
    if st.button("Clear RAG chat"):
        st.session_state.rag_messages = []
        st.rerun()

render_messages(st.session_state.rag_messages)

if user_input := st.chat_input("Ask about your documents..."):
    st.session_state.rag_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    chunks = retrieve(user_input, k=k)
    context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."
    system = f"Answer using ONLY the context below. If not found, say so clearly.\n\nContext:\n{context}"

    with st.chat_message("assistant"):
        api_messages = [{"role": "system", "content": system}] + st.session_state.rag_messages
        stream = client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=api_messages,
            stream=True,
        )
        reply = st.write_stream(stream)

    st.session_state.rag_messages.append({"role": "assistant", "content": reply})

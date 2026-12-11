# exercises.py - Module 18 Exercises (Adapted for OpenRouter)
import asyncio
import base64
import json
import os
import time
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

load_dotenv()

st.set_page_config(page_title="Module 18 Exercises", page_icon="🧪", layout="wide")
st.title("🧪 Module 18 Exercises — Streamlit AI Apps")

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@st.cache_resource
def get_clients() -> tuple[OpenAI, AsyncOpenAI]:
    sync_client = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
    async_client = AsyncOpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
    return sync_client, async_client


client, async_client = get_clients()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Model Comparison",
    "2. Chat + JSON Export",
    "3. Image Q&A",
    "4. RAG + Analytics",
])

# ==============================================================================
# EXERCISE 1: Model Comparison App (asyncio.gather side-by-side)
# ==============================================================================
with tab1:
    st.subheader("Exercise 1: Side-by-Side Model Comparison")
    models_to_compare = [
        "meta-llama/llama-3.1-70b-instruct",
        "openai/gpt-4o-mini",
    ]
    prompt_ex1 = st.text_input(
        "Masukkan prompt untuk dibandingkan:",
        value="Explain Retrieval-Augmented Generation (RAG) in 3 concise bullet points.",
        key="ex1_prompt",
    )

    async def call_model_async(model_name: str, prompt: str) -> dict:
        start = time.perf_counter()
        resp = await async_client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        tokens = resp.usage.total_tokens if resp.usage else 0
        return {
            "model": model_name,
            "content": resp.choices[0].message.content,
            "latency_ms": latency_ms,
            "tokens": tokens,
        }

    async def run_comparison(prompt: str) -> list[dict]:
        tasks = [call_model_async(m, prompt) for m in models_to_compare]
        return await asyncio.gather(*tasks)

    if st.button("Compare Models", key="ex1_btn") and prompt_ex1:
        with st.spinner("Calling both models concurrently..."):
            results = asyncio.run(run_comparison(prompt_ex1))

        cols = st.columns(2)
        for col, res in zip(cols, results):
            with col:
                st.markdown(f"### `{res['model']}`")
                m1, m2 = st.columns(2)
                m1.metric("Latency", f"{res['latency_ms']} ms")
                m2.metric("Total Tokens", res["tokens"])
                st.markdown(res["content"])

# ==============================================================================
# EXERCISE 2: Chat App with JSON Export
# ==============================================================================
with tab2:
    st.subheader("Exercise 2: Chat App + Export Conversation to JSON")

    if "ex2_messages" not in st.session_state:
        st.session_state.ex2_messages = []

    col_chat2, col_ctrl2 = st.columns([3, 1])
    with col_ctrl2:
        chat_model = st.selectbox(
            "Model",
            ["openai/gpt-4o-mini", "meta-llama/llama-3.1-70b-instruct"],
            key="ex2_model",
        )
        json_data = json.dumps(st.session_state.ex2_messages, indent=2)
        st.download_button(
            label="⬇️ Export Chat (JSON)",
            data=json_data,
            file_name="chat_history.json",
            mime="application/json",
            use_container_width=True,
        )
        if st.button("Clear Chat", key="ex2_clear", use_container_width=True):
            st.session_state.ex2_messages = []
            st.rerun()

    with col_chat2:
        for msg in st.session_state.ex2_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if user_msg := st.chat_input("Type a message for Exercise 2...", key="ex2_input"):
            st.session_state.ex2_messages.append({"role": "user", "content": user_msg})
            with st.chat_message("user"):
                st.markdown(user_msg)

            with st.chat_message("assistant"):
                stream = client.chat.completions.create(
                    model=chat_model,
                    messages=st.session_state.ex2_messages,
                    stream=True,
                )
                reply = st.write_stream(
                    chunk.choices[0].delta.content
                    for chunk in stream
                    if chunk.choices[0].delta.content
                )
            st.session_state.ex2_messages.append({"role": "assistant", "content": reply})
            st.rerun()

# ==============================================================================
# EXERCISE 3: Image Q&A App (Base64 + Streaming)
# ==============================================================================
with tab3:
    st.subheader("Exercise 3: Image Q&A App")
    uploaded_img = st.file_uploader("Upload gambar (PNG / JPG)", type=["png", "jpg", "jpeg"], key="ex3_img")
    img_question = st.text_input(
        "Pertanyaan tentang gambar:",
        value="Describe what you see in this image in detail.",
        key="ex3_q",
    )

    if uploaded_img:
        st.image(uploaded_img, width=350)
        if st.button("Ask about Image", key="ex3_btn") and img_question:
            img_bytes = uploaded_img.getvalue()
            b64 = base64.b64encode(img_bytes).decode("utf-8")
            mime = uploaded_img.type or "image/png"

            stream = client.chat.completions.create(
                model="openai/gpt-4o-mini",
                max_tokens=512,
                stream=True,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": img_question},
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        ],
                    }
                ],
            )
            st.write_stream(
                chunk.choices[0].delta.content
                for chunk in stream
                if chunk.choices[0].delta.content
            )

# ==============================================================================
# EXERCISE 4: RAG Chat with Usage Analytics Dashboard
# ==============================================================================
with tab4:
    st.subheader("Exercise 4: RAG Chat + Session Usage Analytics")

    if "ex4_chunks" not in st.session_state:
        st.session_state.ex4_chunks = []
    if "ex4_messages" not in st.session_state:
        st.session_state.ex4_messages = []
    if "ex4_stats" not in st.session_state:
        st.session_state.ex4_stats = {"queries": 0, "tokens": 0, "latencies_ms": []}

    def simple_embed(text: str, dim: int = 128) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        for word in text.lower().split():
            vec[hash(word) % dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    col_rag, col_metrics = st.columns([3, 1])

    with col_metrics:
        st.markdown("### 📊 Session Analytics")
        stats = st.session_state.ex4_stats
        avg_lat = (
            round(sum(stats["latencies_ms"]) / len(stats["latencies_ms"]), 1)
            if stats["latencies_ms"]
            else 0.0
        )
        st.metric("Total Queries", stats["queries"])
        st.metric("Total Tokens Used", stats["tokens"])
        st.metric("Avg Retrieval Latency", f"{avg_lat} ms")

        st.divider()
        doc_file = st.file_uploader("Upload .txt / .md", type=["txt", "md"], key="ex4_doc")
        if doc_file and st.button("Index Document", key="ex4_idx"):
            raw_text = doc_file.read().decode("utf-8", errors="ignore")
            chunks = [raw_text[i : i + 400] for i in range(0, len(raw_text), 350) if raw_text[i : i + 400].strip()]
            st.session_state.ex4_chunks = [(c, simple_embed(c)) for c in chunks]
            st.success(f"Indexed {len(chunks)} chunks!")

    with col_rag:
        for msg in st.session_state.ex4_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if rag_q := st.chat_input("Ask about your document...", key="ex4_input"):
            st.session_state.ex4_messages.append({"role": "user", "content": rag_q})
            with st.chat_message("user"):
                st.markdown(rag_q)

            # Measure retrieval latency
            t0 = time.perf_counter()
            if st.session_state.ex4_chunks:
                q_vec = simple_embed(rag_q)
                scored = sorted(
                    st.session_state.ex4_chunks,
                    key=lambda item: float(np.dot(q_vec, item[1])),
                    reverse=True,
                )
                top_context = "\n\n---\n\n".join(c for c, _ in scored[:3])
            else:
                top_context = "No document uploaded yet."
            ret_ms = (time.perf_counter() - t0) * 1000

            resp = client.chat.completions.create(
                model="openai/gpt-4o-mini",
                messages=[
                    {"role": "system", "content": f"Answer using ONLY this context:\n\n{top_context}"},
                    {"role": "user", "content": rag_q},
                ],
            )
            ans = resp.choices[0].message.content
            used_tokens = resp.usage.total_tokens if resp.usage else 0

            # Update analytics
            st.session_state.ex4_stats["queries"] += 1
            st.session_state.ex4_stats["tokens"] += used_tokens
            st.session_state.ex4_stats["latencies_ms"].append(ret_ms)

            st.session_state.ex4_messages.append({"role": "assistant", "content": ans})
            st.rerun()

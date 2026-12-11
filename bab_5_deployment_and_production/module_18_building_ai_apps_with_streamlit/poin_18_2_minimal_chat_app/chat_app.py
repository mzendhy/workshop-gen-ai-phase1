# chat_app.py
import streamlit as st
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="centered")
st.title("AI Chat")

# ── Client (cached - created once per server process) ─────────────────────────
@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )

client = get_client()

# ── Session state initialisation ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": str, "content": str}

# ── Sidebar settings ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    model = st.selectbox(
        "Model",
        [
            "openai/gpt-4o-mini",
            "meta-llama/llama-3.1-70b-instruct",
            "openrouter/free",
        ],
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    max_tokens = st.number_input("Max tokens", min_value=64, max_value=4096, value=1024, step=64)
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=100,
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ── Render existing messages ──────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Handle new user input ─────────────────────────────────────────────────────
if user_input := st.chat_input("Type a message..."):
    # Add and display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream assistant response
    with st.chat_message("assistant"):
        api_messages = [{"role": "system", "content": system_prompt}] + st.session_state.messages
        stream = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=api_messages,
            stream=True,
        )
        response_text = st.write_stream(stream)

    st.session_state.messages.append({"role": "assistant", "content": response_text})

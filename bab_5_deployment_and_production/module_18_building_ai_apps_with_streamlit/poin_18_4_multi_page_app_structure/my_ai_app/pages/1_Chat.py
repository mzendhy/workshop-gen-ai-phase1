import streamlit as st
from utils.clients import get_openrouter_client
from components.chat import render_messages, init_session
from components.sidebar import render_model_settings

st.set_page_config(page_title="Chat", page_icon="💬")
st.title("💬 AI Chat")

client = get_openrouter_client()
init_session("chat_messages")

with st.sidebar:
    model, temperature, max_tokens = render_model_settings()
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=100,
    )
    if st.button("Clear chat"):
        st.session_state.chat_messages = []
        st.rerun()

render_messages(st.session_state.chat_messages)

if user_input := st.chat_input("Type a message..."):
    st.session_state.chat_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        api_messages = [{"role": "system", "content": system_prompt}] + st.session_state.chat_messages
        stream = client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=api_messages,
            stream=True,
        )
        reply = st.write_stream(stream)

    st.session_state.chat_messages.append({"role": "assistant", "content": reply})

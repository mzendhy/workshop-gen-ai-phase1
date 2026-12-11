import streamlit as st

def render_model_settings() -> tuple[str, float, int]:
    st.header("Model Settings")
    model = st.selectbox(
        "Model",
        ["openai/gpt-4o-mini", "meta-llama/llama-3.1-70b-instruct"],
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    max_tokens = st.number_input("Max tokens", min_value=64, max_value=4096, value=1024, step=64)
    return model, temperature, int(max_tokens)

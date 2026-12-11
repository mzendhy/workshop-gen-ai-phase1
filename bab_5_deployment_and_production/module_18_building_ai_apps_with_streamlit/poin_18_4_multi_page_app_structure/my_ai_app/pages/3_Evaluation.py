import json
import streamlit as st
from utils.clients import get_openrouter_client
from components.sidebar import render_model_settings

st.set_page_config(page_title="Evaluation", page_icon="🧪")
st.title("🧪 Simple LLM Evaluation")

client = get_openrouter_client()

with st.sidebar:
    model, _, _ = render_model_settings()

context = st.text_area("Context", value="RAG retrieves external documents at inference time to ground LLM answers.")
question = st.text_input("Question", value="When does RAG retrieve documents?")
answer = st.text_area("Model Answer", value="RAG retrieves external documents during inference time.")

if st.button("Evaluate Faithfulness"):
    with st.spinner("Evaluating..."):
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": 'Score if the answer is grounded in the context (0.0 to 1.0). Return JSON: {"score": float, "reason": "string"}',
                },
                {
                    "role": "user",
                    "content": f"Context: {context}\nQuestion: {question}\nAnswer: {answer}",
                },
            ],
        )
        result = json.loads(resp.choices[0].message.content)
        st.metric("Faithfulness Score", f"{result.get('score', 0):.2f}")
        st.write("**Reason:**", result.get("reason", "-"))

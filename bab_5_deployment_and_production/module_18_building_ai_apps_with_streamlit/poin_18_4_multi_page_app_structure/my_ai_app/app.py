import streamlit as st

st.set_page_config(page_title="My AI App", page_icon="🚀", layout="wide")

st.title("🚀 Multi-Page GenAI Application")
st.write("Pilih halaman di sidebar sebelah kiri untuk mencoba fitur:")

st.markdown("""
- **1 Chat**: Percakapan interaktif dengan LLM via OpenRouter.
- **2 RAG**: Upload dokumen `.txt` atau `.md` dan tanya jawab berdasarkan isi dokumen.
- **3 Evaluation**: Uji kualitas jawaban model menggunakan LLM-as-Judge.
""")

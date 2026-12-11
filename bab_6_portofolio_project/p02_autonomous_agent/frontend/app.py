import json
import uuid
import requests
import streamlit as st

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Autonomous AI Agent",
    page_icon="🤖",
    layout="wide",
)

# --- INISIALISASI SESSION STATE ---
if "session_id" not in st.session_state:
    st.session_state.session_id = f"session_{uuid.uuid4().hex[:8]}"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# --- SIDEBAR ---
with st.sidebar:
    st.title("🤖 Autonomous Agent")
    st.caption("LangGraph ReAct + OpenRouter + FastAPI SSE")

    st.text_input("Session ID", value=st.session_state.session_id, disabled=True)

    if st.button("🔄 New Session", use_container_width=True):
        st.session_state.session_id = f"session_{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Contoh Prompt Uji Coba")

    example_prompts = [
        "Hitung akar kuadrat dari 1849 dikali 17, lalu simpan hasilnya ke catatan berjudul 'Hasil Hitung'.",
        "Jam dan tanggal berapa sekarang? Lalu hitung menggunakan Python ada berapa hari menuju tahun baru 2027.",
        "Cari definisi tentang 'Retrieval-Augmented Generation' di web lalu ringkas dalam 3 poin.",
    ]

    for idx, ex in enumerate(example_prompts):
        if st.button(f"Contoh {idx + 1}", key=f"ex_{idx}", use_container_width=True):
            st.session_state.pending_prompt = ex
            st.rerun()

# --- AREA UTAMA CHAT ---
st.header("Autonomous AI Agent Workspace")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("steps"):
            with st.expander("🛠️ Lihat Langkah & Penggunaan Tools", expanded=False):
                for step in msg["steps"]:
                    st.markdown(step)
        st.markdown(msg["content"])

# Ambil input dari chat box atau tombol contoh di sidebar
user_input = st.chat_input("Berikan tugas ke agen (misal: hitung, eksekusi Python, cari info, simpan catatan)...")
if st.session_state.pending_prompt:
    user_input = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_input:
    # Tampilkan pesan user
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Proses respons asisten via SSE streaming
    with st.chat_message("assistant"):
        status_container = st.status("Agen sedang berpikir & menjalankan tugas...", expanded=True)
        answer_placeholder = st.empty()

        recorded_steps = []
        final_answer = ""

        try:
            with requests.post(
                f"{BACKEND_URL}/agent/query/stream",
                json={
                    "query": user_input,
                    "session_id": st.session_state.session_id,
                },
                stream=True,
                timeout=120,
            ) as response:
                response.raise_for_status()

                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data: "):
                        continue

                    data_str = raw_line[len("data: "):]
                    event = json.loads(data_str)
                    etype = event.get("type")

                    if etype == "tool_call":
                        step_text = f"🔧 **Memanggil Tool `{event['tool']}`** dengan argumen: `{event['args']}`"
                        recorded_steps.append(step_text)
                        status_container.markdown(step_text)

                    elif etype == "tool_result":
                        output_preview = str(event["output"])
                        if len(output_preview) > 300:
                            output_preview = output_preview[:300] + "..."
                        step_text = f"📥 **Hasil `{event['tool']}`:**\n```text\n{output_preview}\n```"
                        recorded_steps.append(step_text)
                        status_container.markdown(step_text)

                    elif etype == "done":
                        final_answer = event.get("answer", "")
                        status_container.update(label="✅ Tugas selesai!", state="complete", expanded=False)
                        answer_placeholder.markdown(final_answer)

                    elif etype == "error":
                        err_msg = f"❌ Error dari server: {event.get('message')}"
                        status_container.update(label="Terjadi kesalahan", state="error", expanded=True)
                        answer_placeholder.error(err_msg)
                        final_answer = err_msg

        except requests.exceptions.ConnectionError:
            err_msg = "❌ Gagal terhubung ke backend FastAPI. Pastikan server `uvicorn` sudah berjalan di port 8000."
            status_container.update(label="Koneksi gagal", state="error", expanded=False)
            answer_placeholder.error(err_msg)
            final_answer = err_msg
        except Exception as e:
            err_msg = f"❌ Terjadi kesalahan: {str(e)}"
            status_container.update(label="Error", state="error", expanded=False)
            answer_placeholder.error(err_msg)
            final_answer = err_msg

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": final_answer,
                "steps": recorded_steps,
            }
        )

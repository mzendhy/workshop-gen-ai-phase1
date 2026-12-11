import os
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

@st.cache_resource
def get_openrouter_client() -> OpenAI:
    api_key = st.secrets.get("OPENROUTER_API_KEY") or os.environ["OPENROUTER_API_KEY"]
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

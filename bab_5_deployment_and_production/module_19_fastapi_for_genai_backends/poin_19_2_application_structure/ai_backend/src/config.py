# src/config.py
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    app_title: str = "GenAI Backend API"
    app_version: str = os.environ.get("APP_VERSION", "1.0.0")

    # Konfigurasi OpenRouter (menggantikan direct OpenAI/Anthropic di PDF)
    openrouter_api_key: str = os.environ.get("OPENROUTER_API_KEY", "")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Model default sesuai Phase sebelumnya
    default_chat_model: str = "meta-llama/llama-3.1-70b-instruct"
    fast_chat_model: str = "openai/gpt-4o-mini"
    embedding_model: str = "openai/text-embedding-3-small"

    # Auth & CORS
    api_keys: tuple[str, ...] = tuple(
        os.environ.get("API_KEYS", "dev-key-123").split(",")
    )
    allowed_origins: list[str] = None  # type: ignore

    def __post_init__(self):
        if self.allowed_origins is None:
            self.allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*").split(",")


settings = Settings()

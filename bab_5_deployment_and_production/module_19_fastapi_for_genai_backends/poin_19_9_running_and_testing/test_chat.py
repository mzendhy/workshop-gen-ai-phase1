# poin_19_9_running_and_testing/test_chat.py
import sys
from pathlib import Path
from dotenv import load_dotenv

# 1. Load .env dari root folder project (PHASE 1/.env)
ROOT_DIR = Path(__file__).resolve().parents[3]
load_dotenv(ROOT_DIR / ".env")

# 2. Arahkan path import ke folder ai_backend di poin_19_2
AI_BACKEND_DIR = (
    Path(__file__).resolve().parents[1]
    / "poin_19_2_application_structure"
    / "ai_backend"
)
sys.path.insert(0, str(AI_BACKEND_DIR))

from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch
from src.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in ("ok", "degraded")


def test_chat_missing_auth():
    response = client.post(
        "/v1/chat",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 403  # missing X-API-Key header


def test_chat_invalid_model():
    response = client.post(
        "/v1/chat",
        headers={"X-API-Key": "dev-key-123"},
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "model": "gpt-9000",
        },
    )
    assert response.status_code == 422  # pydantic validation error

from fastapi import FastAPI, BackgroundTasks, HTTPException, Request, Depends, Security
from fastapi.security import APIKeyHeader
from collections import defaultdict
from openai import AsyncOpenAI
from dotenv import load_dotenv
import sqlite3
import asyncio
import time
import os

load_dotenv()

app = FastAPI(title="Poin 19.7 - Background Tasks & Rate Limiting")

# Klien OpenRouter (disesuaikan dari phase sebelumnya)
client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

# ── 1. Logging interactions in the background (non-blocking) ──────────────────
def log_to_db(session_id: str, query: str, response: str, tokens: int, latency_ms: float):
    """Write interaction log to SQLite. Runs in a thread pool, non-blocking."""
    conn = sqlite3.connect("interactions.db")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS logs "
        "(session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)"
    )
    conn.execute(
        "INSERT INTO logs VALUES (?,?,?,?,?,?)",
        (session_id, query, response[:500], tokens, latency_ms, time.time()),
    )
    conn.commit()
    conn.close()


# ── 2. Simple token-bucket rate limiter ───────────────────────────────────────
class RateLimiter:
    """
    Token-bucket rate limiter keyed by API key or IP.
    Thread-safe with asyncio.Lock.
    """

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self._lock:
            now = time.time()
            window = now - 60.0
            self._buckets[key] = [t for t in self._buckets[key] if t > window]
            if len(self._buckets[key]) >= self.rpm:
                oldest = self._buckets[key][0]
                retry_in = round(60.0 - (now - oldest), 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={"Retry-After": str(retry_in)},
                )
            self._buckets[key].append(now)


# Auth dependency (diambil dari Poin 19.5 agar rate_limit_dep bisa jalan mandiri)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)

async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    valid_keys = set(os.environ.get("API_KEYS", "dev-key-123").split(","))
    if api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key


# Attach to app and use as dependency (set 5 rpm sementara agar mudah dites limit-nya)
rate_limiter = RateLimiter(requests_per_minute=5)

async def rate_limit_dep(req: Request, api_key: str = Depends(verify_api_key)):
    await rate_limiter.check(api_key)
    return api_key


# ── 3. Contoh Endpoint untuk Menguji BackgroundTasks + RateLimiter + OpenRouter ──
@app.post("/chat")
async def chat_with_logging(
    prompt: str,
    background_tasks: BackgroundTasks,
    session_id: str = "session-001",
    api_key: str = Depends(rate_limit_dep),
):
    start = time.perf_counter()

    completion = await client.chat.completions.create(
        model="openai/gpt-4o-mini",  # atau "meta-llama/llama-3.1-70b-instruct"
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
    )

    answer = completion.choices[0].message.content
    tokens = completion.usage.total_tokens if completion.usage else 0
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    # Jalankan penyimpanan ke SQLite di background setelah response dikirim
    background_tasks.add_task(log_to_db, session_id, prompt, answer, tokens, latency_ms)

    return {
        "response": answer,
        "tokens": tokens,
        "latency_ms": latency_ms,
        "note": "Log sedang disimpan ke interactions.db di background.",
    }

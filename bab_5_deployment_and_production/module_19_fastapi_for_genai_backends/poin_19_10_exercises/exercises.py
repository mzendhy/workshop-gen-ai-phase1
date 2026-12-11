from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from typing import Optional, AsyncGenerator, Literal, Annotated
from contextlib import asynccontextmanager
from openai import AsyncOpenAI
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter
import sqlite3
import json
import time
import os
import asyncio
import httpx
from dotenv import load_dotenv

load_dotenv()

# ── Prometheus Custom Metric (Exercise 3) ────────────────────────────────────
LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Total LLM tokens processed",
    ["model", "type"],
)

# ── SQLite ConversationStore (Exercise 2) ────────────────────────────────────
class ConversationStore:
    def __init__(self, db_path: str = "sessions_m19.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            conn.commit()

    def add_message(self, session_id: str, role: str, content: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, time.time()),
            )
            conn.commit()

    def get_history(self, session_id: str) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows]


# ── Lifespan Setup (OpenRouter Client) ───────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.llm = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )
    app.state.store = ConversationStore()
    app.state.start_time = time.time()
    yield
    await app.state.llm.close()


app = FastAPI(title="Module 19 Exercises - OpenRouter", lifespan=lifespan)

# Aktifkan Prometheus metrics otomatis di /metrics (Exercise 3)
Instrumentator().instrument(app).expose(app, endpoint="/metrics")

# ── Auth Dependency ──────────────────────────────────────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)

async def verify_api_key(api_key: str = Depends(api_key_header)) -> str:
    valid_keys = set(os.environ.get("API_KEYS", "dev-key-123").split(","))
    if api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key


# ── Pydantic Models ──────────────────────────────────────────────────────────
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    messages: list[Message]
    session_id: str = Field(default="default-session")
    model: str = Field(default="openai/gpt-4o-mini")
    temperature: float = 0.7
    max_tokens: int = 512
    system_prompt: Optional[str] = None

class EmbedRequest(BaseModel):
    texts: Annotated[list[str], Field(min_length=1, max_length=100)]
    model: str = Field(default="openai/text-embedding-3-small")

class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    count: int


# ── EXERCISE 1: POST /v1/embed ───────────────────────────────────────────────
@app.post("/v1/embed", response_model=EmbedResponse)
async def create_embeddings(
    request: EmbedRequest,
    api_key: str = Depends(verify_api_key),
) -> EmbedResponse:
    response = await app.state.llm.embeddings.create(
        model=request.model,
        input=request.texts,
    )
    sorted_data = sorted(response.data, key=lambda x: x.index)
    vectors = [item.embedding for item in sorted_data]
    return EmbedResponse(
        embeddings=vectors,
        model=request.model,
        count=len(vectors),
    )


# ── EXERCISE 2: Persistent Session & GET /v1/sessions/{session_id} ───────────
@app.post("/v1/chat")
async def chat_with_persistence(
    request: ChatRequest,
    api_key: str = Depends(verify_api_key),
) -> dict:
    start = time.perf_counter()
    store: ConversationStore = app.state.store

    latest_user_msg = request.messages[-1].content
    store.add_message(request.session_id, "user", latest_user_msg)

    api_messages = []
    if request.system_prompt:
        api_messages.append({"role": "system", "content": request.system_prompt})
    api_messages.extend([{"role": m.role, "content": m.content} for m in request.messages])

    response = await app.state.llm.chat.completions.create(
        model=request.model,
        messages=api_messages,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )

    reply_text = response.choices[0].message.content or ""
    store.add_message(request.session_id, "assistant", reply_text)

    in_tokens = response.usage.prompt_tokens if response.usage else 0
    out_tokens = response.usage.completion_tokens if response.usage else 0
    LLM_TOKENS_TOTAL.labels(model=request.model, type="input").inc(in_tokens)
    LLM_TOKENS_TOTAL.labels(model=request.model, type="output").inc(out_tokens)

    return {
        "response": reply_text,
        "session_id": request.session_id,
        "model": request.model,
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }

@app.get("/v1/sessions/{session_id}")
async def get_session_history(
    session_id: str,
    api_key: str = Depends(verify_api_key),
) -> dict:
    history = app.state.store.get_history(session_id)
    if not history:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return {"session_id": session_id, "messages": history}


# ── Streaming Endpoint (Untuk diuji di Exercise 4) ───────────────────────────
async def stream_openrouter_sse(
    messages: list[dict],
    model: str,
    max_tokens: int,
    temperature: float,
) -> AsyncGenerator[str, None]:
    try:
        stream = await app.state.llm.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
        )
        total_tokens = 0
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token_text = chunk.choices[0].delta.content
                yield f"data: {json.dumps({'type': 'token', 'content': token_text})}\n\n"
            if getattr(chunk, "usage", None):
                total_tokens = chunk.usage.total_tokens

        if total_tokens == 0:
            total_tokens = max(1, sum(len(m["content"].split()) for m in messages))

        LLM_TOKENS_TOTAL.labels(model=model, type="total").inc(total_tokens)
        yield f"data: {json.dumps({'type': 'done', 'total_tokens': total_tokens})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"

@app.post("/v1/chat/stream")
async def chat_stream(
    request: ChatRequest,
    api_key: str = Depends(verify_api_key),
) -> StreamingResponse:
    api_messages = []
    if request.system_prompt:
        api_messages.append({"role": "system", "content": request.system_prompt})
    api_messages.extend([{"role": m.role, "content": m.content} for m in request.messages])

    return StreamingResponse(
        stream_openrouter_sse(
            messages=api_messages,
            model=request.model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── EXERCISE 4: Integration Test untuk Streaming dengan httpx.AsyncClient ────
async def run_streaming_integration_test():
    transport = httpx.ASGITransport(app=app)
    async with lifespan(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {
                "messages": [{"role": "user", "content": "Say hello in 3 words."}],
                "model": "openai/gpt-4o-mini",
                "max_tokens": 50,
            }
            headers = {"X-API-Key": "dev-key-123"}

            done_event_data = None
            chunk_count = 0

            async with client.stream("POST", "/v1/chat/stream", json=payload, headers=headers) as resp:
                assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    assert line.startswith("data: "), f"Invalid SSE line: {line}"
                    data = json.loads(line[6:])
                    chunk_count += 1
                    print("SSE Event:", data)

                    if data.get("type") == "done":
                        done_event_data = data

            assert done_event_data is not None, "Did not receive 'done' event at the end"
            assert done_event_data["total_tokens"] > 0, "Total token count must be positive"
            print(f"\n[PASS] Integration test sukses! Total event: {chunk_count}, Tokens: {done_event_data['total_tokens']}")


if __name__ == "__main__":
    asyncio.run(run_streaming_integration_test())

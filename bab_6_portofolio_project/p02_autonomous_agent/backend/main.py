from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import AsyncGenerator
from fastapi import BackgroundTasks, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from backend.agent import agent_executor

app = FastAPI(title="Autonomous AI Agent API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "agent_logs.db"


def init_db():
    """Inisialisasi database SQLite sederhana untuk logging interaksi."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS interaction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            query TEXT,
            final_answer TEXT,
            timestamp TEXT
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


def log_interaction(session_id: str, query: str, final_answer: str):
    """Menyimpan riwayat tanya-jawab ke SQLite di background."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO interaction_logs (session_id, query, final_answer, timestamp) VALUES (?, ?, ?, ?)",
        (session_id, query, final_answer, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: str = Field(default="default_session")


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "Autonomous AI Agent"}


async def agent_event_stream(
    query: str, session_id: str, background_tasks: BackgroundTasks
) -> AsyncGenerator[str, None]:
    """Menjalankan graph LangGraph dan mengirim setiap event langkah sebagai SSE."""
    config = {"configurable": {"thread_id": session_id}}
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "iterations": 0,
    }

    final_answer = ""

    try:
        async for event in agent_executor.astream(
            initial_state, config=config, stream_mode="updates"
        ):
            for node_name, node_output in event.items():
                messages = node_output.get("messages", [])
                for msg in messages:
                    if isinstance(msg, AIMessage):
                        if msg.tool_calls:
                            for tc in msg.tool_calls:
                                payload = {
                                    "type": "tool_call",
                                    "tool": tc["name"],
                                    "args": tc["args"],
                                }
                                yield f"data: {json.dumps(payload)}\n\n"
                        elif msg.content:
                            final_answer = msg.content
                    elif isinstance(msg, ToolMessage):
                        payload = {
                            "type": "tool_result",
                            "tool": msg.name,
                            "output": msg.content,
                        }
                        yield f"data: {json.dumps(payload)}\n\n"

        # Kirim event akhir berisi jawaban final
        done_payload = {"type": "done", "answer": final_answer}
        yield f"data: {json.dumps(done_payload)}\n\n"

        # Simpan log secara non-blocking
        background_tasks.add_task(log_interaction, session_id, query, final_answer)

    except Exception as e:
        err_payload = {"type": "error", "message": str(e)}
        yield f"data: {json.dumps(err_payload)}\n\n"


@app.post("/agent/query/stream")
async def stream_agent(req: QueryRequest, background_tasks: BackgroundTasks):
    return StreamingResponse(
        agent_event_stream(req.query, req.session_id, background_tasks),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

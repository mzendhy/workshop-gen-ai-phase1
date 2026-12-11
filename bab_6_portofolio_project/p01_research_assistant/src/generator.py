from __future__ import annotations
import os
from collections.abc import Generator
from typing import Any
from src.indexer import get_openrouter_client

SYSTEM_PROMPT = """You are a rigorous AI Research Assistant.
Answer the user's question ONLY using the provided context excerpts below.

Rules:
1. Cite every factual claim using inline markers like [Source 1], [Source 2], etc., matching the source numbers provided in the context.
2. You may combine multiple sources in one claim, e.g., [Source 1][Source 3].
3. If the provided context does not contain enough information to answer the question, explicitly state that the uploaded documents do not cover that information. Do NOT guess or use outside knowledge.
4. Keep your answer clear, structured, and directly grounded in the excerpts. Respond in the same language as the user's question."""


def format_context_block(chunks: list[dict[str, Any]]) -> str:
    """Memformat daftar chunks menjadi blok konteks bernomor untuk prompt."""
    formatted_parts = []
    for idx, chunk in enumerate(chunks, start=1):
        header = f"[Source {idx}] (File: {chunk['source']}, Page: {chunk['page']}, Similarity: {chunk['similarity']})"
        formatted_parts.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(formatted_parts)


def stream_rag_answer(
    query: str,
    chunks: list[dict[str, Any]],
    chat_history: list[dict[str, str]] | None = None,
    temperature: float = 0.2,
) -> Generator[str, None, None]:
    """Mengalirkan (stream) jawaban RAG dari OpenRouter berdasarkan konteks."""
    client = get_openrouter_client()
    model = os.getenv("CHAT_MODEL", "openai/gpt-4o-mini")

    context_block = format_context_block(chunks)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    # Sertakan maksimal 4 pesan riwayat terakhir agar percakapan tetap nyambung
    if chat_history:
        for msg in chat_history[-4:]:
            messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

    user_prompt = (
        f"Context Excerpts:\n\n{context_block}\n\n"
        f"---\n\n"
        f"Question: {query}"
    )
    messages.append({"role": "user", "content": user_prompt})

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
    )

    for event in stream:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content

import re
from typing import Any


def extract_cited_indices(answer_text: str) -> list[int]:
    """Mengekstrak nomor [Source N] unik yang muncul di dalam jawaban LLM."""
    matches = re.findall(r"\[Source\s+(\d+)\]", answer_text, flags=re.IGNORECASE)
    seen: set[int] = set()
    ordered_indices: list[int] = []
    for m in matches:
        num = int(m)
        if num not in seen:
            seen.add(num)
            ordered_indices.append(num)
    return ordered_indices


def build_citation_list(
    answer_text: str,
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Memetakan nomor sitasi yang dipakai LLM ke detail metadata chunk aslinya."""
    cited_indices = extract_cited_indices(answer_text)
    citations: list[dict[str, Any]] = []

    for idx in cited_indices:
        if 1 <= idx <= len(retrieved_chunks):
            chunk = retrieved_chunks[idx - 1]
            citations.append({
                "source_num": idx,
                "source": chunk["source"],
                "page": chunk["page"],
                "similarity": chunk["similarity"],
                "excerpt": chunk["text"],
            })

    return citations

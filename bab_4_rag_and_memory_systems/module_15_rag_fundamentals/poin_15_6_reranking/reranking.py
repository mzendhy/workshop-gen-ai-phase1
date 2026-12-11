import os
import json
from dataclasses import dataclass
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Konfigurasi client menggunakan OpenRouter sesuai file .env
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# Kamu bisa memilih "openai/gpt-4o-mini" atau "meta-llama/llama-3.1-70b-instruct"
RERANK_MODEL = "openai/gpt-4o-mini"


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 -> rerank -> return top-3.
    """
    if not chunks:
        return []

    # Format candidates for scoring
    candidate_texts = "\n\n".join(
        f"[Candidate {i+1}]\n{chunk.text}"
        for i, chunk in enumerate(chunks)
    )

    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON array of integers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: [score1, score2, ...]"""

    response = client.chat.completions.create(
        model=RERANK_MODEL,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )

    try:
        content = response.choices[0].message.content.strip()
        # Membersihkan markdown fence jika model mengembalikan ```json ... ```
        content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        raw = json.loads(content)
        
        # Handle both {"scores": [...]} and [...] formats
        scores = raw if isinstance(raw, list) else list(raw.values())[0]
        scores = [float(s) for s in scores]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
        # Fall back to original order if parsing fails
        return chunks[:top_k]

    # Apply LLM scores and sort
    scored = [
        (chunk, llm_score)
        for chunk, llm_score in zip(chunks, scores)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top_k chunks with updated scores
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0  # normalise to [0, 1]
        reranked.append(chunk)

    return reranked


def retrieve_and_rerank(
    query: str,
    retriever,
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


# Contoh pengujian mandiri (dummy data) agar script bisa langsung di-run
if __name__ == "__main__":
    sample_chunks = [
        RetrievedChunk(
            text="Python is a popular programming language used in web development.",
            doc_id="doc_1",
            chunk_index=0,
            score=0.75,
            metadata={},
        ),
        RetrievedChunk(
            text="Reranking uses an LLM-as-judge or cross-encoder to accurately score retrieved chunks.",
            doc_id="doc_2",
            chunk_index=1,
            score=0.72,
            metadata={},
        ),
        RetrievedChunk(
            text="ChromaDB is a vector database for storing document embeddings.",
            doc_id="doc_3",
            chunk_index=0,
            score=0.74,
            metadata={},
        ),
    ]

    test_query = "How does reranking improve RAG?"
    print(f"Query: {test_query}\n")
    
    results = llm_rerank(test_query, sample_chunks, top_k=2)
    for i, res in enumerate(results, 1):
        print(f"[{i}] Score: {res.score:.2f} | {res.doc_id}: {res.text}")

import os, json
from dataclasses import dataclass
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Disesuaikan untuk menggunakan OpenRouter sesuai .env
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


# Struktur data & Retriever (diambil dari Modul 15 agar skrip bisa langsung jalan)
@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class DummyRAGRetriever:
    """Simulasi RAGRetriever dari Modul 15 untuk pengujian multi-hop secara mandiri."""

    def __init__(self, knowledge_base: list[RetrievedChunk]):
        self.knowledge_base = knowledge_base

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        query_words = set(query.lower().split())
        scored = []
        for chunk in self.knowledge_base:
            chunk_words = set(chunk.text.lower().split())
            overlap = len(query_words & chunk_words)
            if overlap > 0:
                scored.append((overlap, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:k]]


# --- KODE UTAMA DARI PDF POIN 16.5 ---
def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
) -> dict:
    """
    After a first retrieval round, ask the LLM if additional queries
    are needed to fully answer the question.
    """
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",  # Disesuaikan untuk OpenRouter
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.
Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question: {original_question}
Retrieved context:
{retrieved_context}
Partial answer: {answer_so_far}
Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )
    return json.loads(response.choices[0].message.content)


def multi_hop_rag(
    question: str,
    retriever: "DummyRAGRetriever",
    max_hops: int = 3,
    k_per_hop: int = 3,
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.
    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)

        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],  # truncate for the check
            answer_so_far="[not yet generated]",
        )

        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break

        next_query = check["follow_up_queries"][0]
        queries_used.append(next_query)
        print(f" Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


# --- CONTOH PENGUJIAN (MAIN) ---
if __name__ == "__main__":
    # Data contoh yang membutuhkan 2 lompatan (multi-hop) untuk dijawab
    sample_docs = [
        RetrievedChunk(
            text="Proyek Orion dipimpin oleh Dr. Aris Pratama sejak tahun 2024.",
            doc_id="doc_tim",
            chunk_index=0,
            score=0.9,
            metadata={},
        ),
        RetrievedChunk(
            text="Dr. Aris Pratama adalah lulusan doktoral dari Institut Teknologi Sepuluh Nopember (ITS).",
            doc_id="doc_profil",
            chunk_index=0,
            score=0.85,
            metadata={},
        ),
        RetrievedChunk(
            text="Anggaran Proyek Orion sebesar 500 juta rupiah.",
            doc_id="doc_anggaran",
            chunk_index=0,
            score=0.8,
            metadata={},
        ),
    ]

    retriever = DummyRAGRetriever(sample_docs)
    pertanyaan = "Dari universitas mana pemimpin Proyek Orion berasal?"

    print(f"Pertanyaan awal: {pertanyaan}\n")
    hasil = multi_hop_rag(pertanyaan, retriever=retriever, max_hops=3, k_per_hop=2)

    print("\n--- HASIL MULTI-HOP ---")
    print(f"Total Hop       : {hasil['hops']}")
    print(f"Query digunakan : {hasil['queries_used']}")
    print("Chunks terkumpul:")
    for c in hasil["chunks"]:
        print(f" - [{c.doc_id}] {c.text}")

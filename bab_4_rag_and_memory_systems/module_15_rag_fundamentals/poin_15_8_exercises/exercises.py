import os
import re
import json
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()

# Konfigurasi OpenRouter Client
client_llm = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)
MODEL_NAME = "openai/gpt-4o-mini"


# ==============================================================================
# LATIHAN 2: ChunkQualityScorer
# ==============================================================================
class ChunkQualityScorer:
    """Menilai kualitas chunk berdasarkan panjang kalimat, kekayaan kosakata, dan keutuhan batas kalimat."""

    def score(self, chunk: str) -> dict:
        text = chunk.strip()
        if not text:
            return {"overall_score": 0.0, "details": "Empty chunk"}

        # 1. Rata-rata panjang kalimat (dalam kata)
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        words = re.findall(r"\b\w+\b", text.lower())
        avg_sentence_len = len(words) / max(len(sentences), 1)
        # Skor optimal jika rata-rata panjang kalimat berada di kisaran 10 - 25 kata
        if 10 <= avg_sentence_len <= 25:
            sentence_len_score = 1.0
        else:
            sentence_len_score = max(0.0, 1.0 - abs(avg_sentence_len - 17.5) / 25.0)

        # 2. Kekayaan kosakata (Type-Token Ratio: unique words / total words)
        vocab_richness = len(set(words)) / max(len(words), 1)

        # 3. Pengecekan apakah terpotong di tengah kalimat
        starts_clean = text[0].isupper() or text[0].isdigit()
        ends_clean = text[-1] in ".!?\"'"
        boundary_score = (0.5 if starts_clean else 0.0) + (0.5 if ends_clean else 0.0)

        # Skor gabungan (bobot: 30% panjang kalimat, 30% kosakata, 40% keutuhan kalimat)
        overall = round((0.3 * sentence_len_score) + (0.3 * vocab_richness) + (0.4 * boundary_score), 3)

        return {
            "overall_score": overall,
            "avg_sentence_length": round(avg_sentence_len, 2),
            "vocabulary_richness": round(vocab_richness, 3),
            "starts_clean": starts_clean,
            "ends_clean": ends_clean,
            "boundary_score": boundary_score,
        }


# ==============================================================================
# DATASET SAMPEL UNTUK LATIHAN 3 & 4 (5 Dokumen & 10 Pasang QA)
# ==============================================================================
SAMPLE_DOCS = {
    "doc_rag": (
        "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation. "
        "Instead of relying solely on parametric memory, the model fetches relevant external documents "
        "from a vector database before generating an answer. This reduces hallucinations significantly."
    ),
    "doc_chunking": (
        "Chunking is the process of splitting long documents into smaller segments. "
        "Fixed-size chunking splits text by character or token counts, whereas semantic chunking "
        "groups sentences based on embedding similarity to preserve topical coherence."
    ),
    "doc_embeddings": (
        "Text embeddings convert words and sentences into dense numerical vectors in high-dimensional space. "
        "Cosine similarity is commonly used to measure the semantic closeness between a query vector "
        "and stored document chunk vectors."
    ),
    "doc_reranking": (
        "Reranking improves retrieval precision by reordering candidate documents returned by initial search. "
        "Cross-encoders or LLM-based rerankers evaluate the query and document together, yielding higher "
        "accuracy than bi-encoder dot products alone."
    ),
    "doc_rrf": (
        "Reciprocal Rank Fusion (RRF) is an algorithm that merges ranked result lists from multiple queries "
        "or retrievers. Each document receives a score of 1 divided by (k + rank), where k is typically 60. "
        "Documents appearing consistently near the top across lists achieve the highest combined score."
    ),
}

QA_PAIRS = [
    ("What does RAG combine to reduce hallucinations?", "doc_rag"),
    ("Where does a RAG model fetch external documents from?", "doc_rag"),
    ("How does semantic chunking group sentences?", "doc_chunking"),
    ("What is the difference between fixed-size and semantic chunking?", "doc_chunking"),
    ("What metric measures semantic closeness between vectors?", "doc_embeddings"),
    ("What do text embeddings convert sentences into?", "doc_embeddings"),
    ("How do cross-encoders improve retrieval precision?", "doc_reranking"),
    ("What is the purpose of reranking candidate documents?", "doc_reranking"),
    ("What is the formula used in Reciprocal Rank Fusion?", "doc_rrf"),
    ("What is the typical value of constant k in RRF?", "doc_rrf"),
]


def split_by_size(text: str, size: int) -> list[str]:
    overlap = int(size * 0.1)
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


# ==============================================================================
# LATIHAN 3: Perbandingan Ukuran Chunk (256, 512, 1024) dengan Precision@3
# ==============================================================================
def run_exercise_3():
    print("\n=== LATIHAN 3: Perbandingan Chunk Size (Precision@3) ===")
    chroma_client = chromadb.Client()

    for size in [256, 512, 1024]:
        col_name = f"eval_chunk_{size}"
        collection = chroma_client.get_or_create_collection(name=col_name)

        ids, docs, metas = [], [], []
        for doc_id, content in SAMPLE_DOCS.items():
            # Memperpanjang teks simulasi agar perbedaan 256/512/1024 terlihat jelas
            extended_content = (content + " ") * 4
            chunks = split_by_size(extended_content, size)
            for idx, ch in enumerate(chunks):
                ids.append(f"{doc_id}_{idx}")
                docs.append(ch)
                metas.append({"doc_id": doc_id})

        collection.add(ids=ids, documents=docs, metadatas=metas)

        precisions = []
        for question, expected_doc_id in QA_PAIRS:
            results = collection.query(query_texts=[question], n_results=3)
            retrieved_docs = [m["doc_id"] for m in results["metadatas"][0]]
            relevant_count = sum(1 for d in retrieved_docs if d == expected_doc_id)
            precisions.append(relevant_count / 3.0)

        avg_p3 = sum(precisions) / len(precisions)
        print(f"Chunk Size {size:4d} karakter | Total Chunks: {len(docs):2d} | Mean Precision@3: {avg_p3:.3f}")


# ==============================================================================
# LATIHAN 4: Query Expansion + Reciprocal Rank Fusion (RRF)
# ==============================================================================
def generate_query_paraphrases(query: str, n: int = 3) -> list[str]:
    """Menggunakan OpenRouter LLM untuk membuat n parafrase dari kueri asli."""
    prompt = (
        f"Generate {n} distinct paraphrases of the following search query to improve document retrieval. "
        f"Return ONLY a JSON array of strings, without markdown formatting.\n\nQuery: {query}"
    )
    response = client_llm.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    raw = response.choices[0].message.content.strip()
    # Bersihkan blok markdown jika model tetap menyertakannya
    raw = re.sub(r"^```json|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        paraphrases = json.loads(raw)
        if isinstance(paraphrases, list):
            return [str(p) for p in paraphrases[:n]]
    except json.JSONDecodeError:
        pass
    return [line.strip("- ").strip() for line in raw.splitlines() if line.strip()][:n]


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Menggabungkan beberapa daftar hasil ranking menggunakan rumus RRF: 1 / (k + rank)."""
    rrf_scores: dict[str, float] = {}
    for result_list in ranked_lists:
        for rank, doc_id in enumerate(result_list, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank))

    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def run_exercise_4():
    print("\n=== LATIHAN 4: Query Expansion + Reciprocal Rank Fusion ===")
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(name="rrf_collection")

    collection.add(
        ids=list(SAMPLE_DOCS.keys()),
        documents=list(SAMPLE_DOCS.values()),
    )

    original_query = "How do you merge search rankings from different query variations?"
    paraphrases = generate_query_paraphrases(original_query, n=3)
    all_queries = [original_query] + paraphrases

    print(f"Kueri Asli : {original_query}")
    for i, p in enumerate(paraphrases, 1):
        print(f"Parafrase {i}: {p}")

    ranked_lists = []
    for q in all_queries:
        res = collection.query(query_texts=[q], n_results=5)
        ranked_lists.append(res["ids"][0])

    fused_results = reciprocal_rank_fusion(ranked_lists, k=60)
    print("\nHasil Akhir RRF (Top 3):")
    for rank, (doc_id, score) in enumerate(fused_results[:3], start=1):
        print(f"  {rank}. {doc_id} (RRF Score: {score:.5f})")


if __name__ == "__main__":
    # Uji Latihan 2
    print("=== LATIHAN 2: ChunkQualityScorer ===")
    scorer = ChunkQualityScorer()
    good_chunk = "Retrieval-Augmented Generation improves factual accuracy. It grounds answers in retrieved documents."
    bad_chunk = "and the vectors are then multiplied by the matrix without finishing the"
    print("Good Chunk Score:", scorer.score(good_chunk))
    print("Bad Chunk Score :", scorer.score(bad_chunk))

    # Uji Latihan 3
    run_exercise_3()

    # Uji Latihan 4
    run_exercise_4()

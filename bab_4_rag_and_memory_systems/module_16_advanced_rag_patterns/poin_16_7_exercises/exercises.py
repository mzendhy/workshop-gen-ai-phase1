import os
import re
import csv
import json
import numpy as np
import chromadb
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Any
from openai import OpenAI
from rank_bm25 import BM25Okapi
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# ==============================================================================
# KONFIGURASI CLIENT OPENROUTER (Disesuaikan dari pola OpenAI/Anthropic di PDF)
# ==============================================================================
client = OpenAI(
    base_url="[https://openrouter.ai/api/v1](https://openrouter.ai/api/v1)",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

LLM_MODEL = "openai/gpt-4o-mini"  # Bisa diganti "meta-llama/llama-3.1-70b-instruct"
EMBED_MODEL = "openai/text-embedding-3-small"


def parse_json_response(raw_text: str) -> dict:
    """Helper aman untuk parsing JSON dari model OpenRouter."""
    cleaned = raw_text.strip()
    cleaned = cleaned.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def embed_texts(texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    """Embed list of texts menggunakan OpenRouter (pola Section 15.3)."""
    response = client.embeddings.create(model=model, input=texts)
    return [e.embedding for e in sorted(response.data, key=lambda x: x.index)]


# ==============================================================================
# KOMPONEN DASAR DARI MODUL 15 & 16 (Disatukan agar file standalone & runnable)
# ==============================================================================
@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict = field(default_factory=dict)


class SimpleRAGStore:
    """Wrapper ChromaDB in-memory untuk menjalankan semua latihan 16.7."""

    def __init__(self, collection_name: str = "module_16_exercises"):
        self._chroma = chromadb.Client()
        self._collection = self._chroma.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, docs: list[dict]) -> None:
        ids = [d["id"] for d in docs]
        texts = [d["text"] for d in docs]
        metas = [d.get("metadata", {"doc_id": d["id"], "chunk_index": 0}) for d in docs]
        embeddings = embed_texts(texts)
        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metas,
        )

    def retrieve(
        self, query: str, k: int = 3, metadata_filter: dict | None = None
    ) -> list[RetrievedChunk]:
        q_emb = embed_texts([query])[0]
        kwargs: dict = {
            "query_embeddings": [q_emb],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            kwargs["where"] = metadata_filter

        results = self._collection.query(**kwargs)
        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - (dist / 2), 4),
                    metadata=meta,
                )
            )
        return sorted(chunks, key=lambda c: c.score, reverse=True)


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Metrik Precision@k dari Section 8.6."""
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k


# ==============================================================================
# EXERCISE 1: HyDE vs Standard Retrieval (Precision@3 pada 10 Test Queries)
# ==============================================================================
def generate_hypothetical_document(query: str) -> str:
    """Pola Section 16.1 menggunakan OpenRouter."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=200,
        temperature=0.3,
        messages=[
            {
                "role": "system",
                "content": (
                    "Write a short, factual passage (3-5 sentences) that would directly answer "
                    "the given question. Write as if you are the ideal document that should be retrieved. "
                    "Do not say 'this passage' - just write the content."
                ),
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content.strip()


def hyde_retrieve(query: str, store: SimpleRAGStore, k: int = 3) -> list[RetrievedChunk]:
    hypothesis = generate_hypothetical_document(query)
    h_emb = embed_texts([hypothesis])[0]
    results = store._collection.query(
        query_embeddings=[h_emb],
        n_results=min(k, store._collection.count()),
        include=["documents", "distances", "metadatas"],
    )
    chunks = []
    for text, dist, meta in zip(
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0],
    ):
        chunks.append(
            RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4),
                metadata=meta,
            )
        )
    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


def run_exercise_1(store: SimpleRAGStore) -> None:
    print("\n" + "=" * 60)
    print("EXERCISE 1: HyDE vs Standard Retrieval (Precision@3)")
    print("=" * 60)

    test_queries = [
        ("How do I fix LLM hallucinations?", ["doc_1"]),
        ("best database for local vector storage", ["doc_2"]),
        ("why split long documents into pieces?", ["doc_3"]),
        ("combining keyword and vector search", ["doc_4"]),
        ("merging rankings without score normalization", ["doc_5"]),
        ("filtering search by year or author", ["doc_6"]),
        ("answering complex multi-step questions", ["doc_7"]),
        ("checking if RAG answer matches context", ["doc_8"]),
        ("reducing token cost in long chats", ["doc_9"]),
        ("improving retrieval for very short queries", ["doc_10"]),
    ]

    std_scores, hyde_scores = [], []
    for query, rel_ids in test_queries:
        std_res = store.retrieve(query, k=3)
        hyde_res = hyde_retrieve(query, store, k=3)

        p_std = precision_at_k([c.doc_id for c in std_res], rel_ids, k=3)
        p_hyde = precision_at_k([c.doc_id for c in hyde_res], rel_ids, k=3)
        std_scores.append(p_std)
        hyde_scores.append(p_hyde)

    print(f"Mean Precision@3 (Standard) : {np.mean(std_scores):.4f}")
    print(f"Mean Precision@3 (HyDE)     : {np.mean(hyde_scores):.4f}")
    print("Catatan: HyDE paling membantu pada query pendek/ambigu karena memperluas konteks semantik.")


# ==============================================================================
# EXERCISE 2: Complete Self-Query System (5 Metadata Fields, 15 Test Queries)
# ==============================================================================
class MetadataFilter(BaseModel):
    field: str
    operator: str
    value: Any


class ParsedQuery(BaseModel):
    semantic_query: str
    filters: list[MetadataFilter]
    explanation: str


def self_query_parse(query: str, metadata_fields: dict[str, str]) -> ParsedQuery:
    """Pola Section 16.2 menggunakan OpenRouter."""
    fields_desc = "\n".join(f" - {k}: {v}" for k, v in metadata_fields.items())
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=300,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": f"""You parse natural language queries into structured search queries.
Available metadata fields:
{fields_desc}

Return ONLY valid JSON matching this schema:
{{
  "semantic_query": "string",
  "filters": [{{"field": "field_name", "operator": "eq|ne|gt|gte|lt|lte|in", "value": <value>}}],
  "explanation": "string"
}}""",
            },
            {"role": "user", "content": query},
        ],
    )
    data = parse_json_response(response.choices[0].message.content)
    return ParsedQuery(**data)


def apply_filters_to_chroma(filters: list[MetadataFilter]) -> dict | None:
    if not filters:
        return None
    op_map = {
        "eq": "$eq", "ne": "$ne", "gt": "$gt", "gte": "$gte",
        "lt": "$lt", "lte": "$lte", "in": "$in",
    }
    if len(filters) == 1:
        f = filters[0]
        return {f.field: {op_map[f.operator]: f.value}}
    return {"$and": [{f.field: {op_map[f.operator]: f.value}} for f in filters]}


def run_exercise_2() -> None:
    print("\n" + "=" * 60)
    print("EXERCISE 2: Self-Query System (5 Fields, 15 Queries)")
    print("=" * 60)

    metadata_fields = {
        "category": "tutorial, reference, case_study, benchmark",
        "year": "integer publication year (e.g., 2024, 2025, 2026)",
        "language": "python, javascript, rust, go",
        "difficulty": "beginner, intermediate, advanced",
        "author": "string author name (e.g., Alice, Bob)",
    }

    queries = [
        "Find Python tutorials about RAG from 2025",
        "Advanced benchmarks comparing LLM retrieval methods",
        "Beginner-friendly introduction to vector databases",
        "Case studies written by Alice in 2026",
        "Rust reference guides for embeddings",
        "Intermediate Python tutorials on LangGraph",
        "Benchmarks published after 2024",
        "JavaScript tutorials for beginners",
        "Advanced Rust case studies by Bob",
        "Reference docs on ChromaDB from 2025",
        "Python benchmarks not written by Alice",
        "Beginner Go tutorials on APIs",
        "Case studies from 2024 or later",
        "Intermediate reference guides in Python",
        "Advanced tutorials by Alice about agents",
    ]

    for i, q in enumerate(queries, 1):
        parsed = self_query_parse(q, metadata_fields)
        where_clause = apply_filters_to_chroma(parsed.filters)
        print(f"[{i:02d}] Query  : {q}")
        print(f"     Search : {parsed.semantic_query!r} | Filter: {where_clause}")


# ==============================================================================
# EXERCISE 3: RRF Merging (BM25 + Dense + HyDE) vs Individual Methods
# ==============================================================================
@dataclass
class RankedResult:
    id: str
    text: str
    score: float


def reciprocal_rank_fusion(
    ranked_lists: list[list[RankedResult]], k: int = 60, top_n: int = 3
) -> list[RankedResult]:
    """Pola Section 16.3."""
    rrf_scores: dict[str, float] = defaultdict(float)
    result_lookup: dict[str, RankedResult] = {}

    for ranked_list in ranked_lists:
        for rank, res in enumerate(ranked_list, start=1):
            rrf_scores[res.id] += 1.0 / (k + rank)
            result_lookup[res.id] = res

    sorted_ids = sorted(rrf_scores, key=lambda rid: rrf_scores[rid], reverse=True)
    return [
        RankedResult(id=rid, text=result_lookup[rid].text, score=round(rrf_scores[rid], 6))
        for rid in sorted_ids[:top_n]
    ]


def run_exercise_3(docs: list[dict], store: SimpleRAGStore) -> None:
    print("\n" + "=" * 60)
    print("EXERCISE 3: RRF (BM25 + Dense + HyDE) vs Individual Methods")
    print("=" * 60)

    # Setup BM25
    tokenized_corpus = [re.findall(r"\w+", d["text"].lower()) for d in docs]
    bm25 = BM25Okapi(tokenized_corpus)

    eval_set = [
        ("How to merge BM25 and dense search?", ["doc_4", "doc_5"]),
        ("Preventing LLM hallucination with context", ["doc_1", "doc_8"]),
        ("Metadata filtering with natural language", ["doc_6"]),
    ]

    scores_tracker = defaultdict(list)

    for query, rel_ids in eval_set:
        # (a) BM25 retrieval
        q_tokens = re.findall(r"\w+", query.lower())
        bm25_raw = bm25.get_scores(q_tokens)
        top_bm25_idx = np.argsort(bm25_raw)[::-1][:5]
        bm25_list = [
            RankedResult(docs[i]["id"], docs[i]["text"], float(bm25_raw[i]))
            for i in top_bm25_idx
        ]

        # (b) Dense retrieval
        dense_chunks = store.retrieve(query, k=5)
        dense_list = [RankedResult(c.doc_id, c.text, c.score) for c in dense_chunks]

        # (c) HyDE retrieval
        hyde_chunks = hyde_retrieve(query, store, k=5)
        hyde_list = [RankedResult(c.doc_id, c.text, c.score) for c in hyde_chunks]

        # RRF Merge
        rrf_list = reciprocal_rank_fusion([bm25_list, dense_list, hyde_list], k=60, top_n=3)

        scores_tracker["BM25"].append(precision_at_k([r.id for r in bm25_list], rel_ids, 3))
        scores_tracker["Dense"].append(precision_at_k([r.id for r in dense_list], rel_ids, 3))
        scores_tracker["HyDE"].append(precision_at_k([r.id for r in hyde_list], rel_ids, 3))
        scores_tracker["RRF_Merged"].append(precision_at_k([r.id for r in rrf_list], rel_ids, 3))

    for method, p_list in scores_tracker.items():
        print(f"{method:<12} -> Mean Precision@3: {np.mean(p_list):.4f}")


# ==============================================================================
# EXERCISE 4: RAGEvalDashboard (20 Test Cases -> CSV + Report Table)
# ==============================================================================
@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float
    answer_relevance: float
    context_recall: float


def llm_judge_score(system_prompt: str, user_prompt: str) -> float:
    """Pola Section 16.6 menggunakan OpenRouter."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=128,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    data = parse_json_response(response.choices[0].message.content)
    return float(data.get("score", 0.0))


class RAGEvalDashboard:
    def __init__(self, store: SimpleRAGStore):
        self.store = store

    def generate_answer(self, question: str, context: str) -> str:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=200,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": "Answer concisely using ONLY the provided context.",
                },
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        )
        return resp.choices[0].message.content.strip()

    def evaluate_cases(self, test_cases: list[dict]) -> list[RAGEvalResult]:
        results: list[RAGEvalResult] = []
        for case in test_cases:
            chunks = self.store.retrieve(case["question"], k=2)
            context = "\n".join(c.text for c in chunks)
            answer = self.generate_answer(case["question"], context)

            faith = llm_judge_score(
                'Score how faithfully the answer is grounded in context. Return JSON: {"score": <float 0-1>}',
                f"Context:\n{context}\n\nAnswer:\n{answer}",
            )
            rel = llm_judge_score(
                'Score how well the answer addresses the question. Return JSON: {"score": <float 0-1>}',
                f"Question: {case['question']}\n\nAnswer: {answer}",
            )
            recall = llm_judge_score(
                'Score how much ground truth info is in context. Return JSON: {"score": <float 0-1>}',
                f"Ground truth: {case['ground_truth']}\n\nContext: {context}",
            )

            results.append(
                RAGEvalResult(
                    question=case["question"],
                    answer=answer,
                    context=context,
                    ground_truth=case["ground_truth"],
                    faithfulness=faith,
                    answer_relevance=rel,
                    context_recall=recall,
                )
            )
        return results

    def save_to_csv(self, results: list[RAGEvalResult], filepath: str = "rag_eval_20.csv") -> None:
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "question",
                    "ground_truth",
                    "answer",
                    "faithfulness",
                    "answer_relevance",
                    "context_recall",
                ],
            )
            writer.writeheader()
            for r in results:
                writer.writerow(
                    {
                        "question": r.question,
                        "ground_truth": r.ground_truth,
                        "answer": r.answer,
                        "faithfulness": r.faithfulness,
                        "answer_relevance": r.answer_relevance,
                        "context_recall": r.context_recall,
                    }
                )
        print(f"\nHasil evaluasi disimpan ke: {filepath}")

    def print_report(self, results: list[RAGEvalResult]) -> None:
        print("\n--- PER-QUESTION SCORES ---")
        print(f"{'No':<4}{'Question':<38}{'Faith':>8}{'Rel':>8}{'Recall':>8}")
        print("-" * 66)
        for i, r in enumerate(results, 1):
            q_short = (r.question[:34] + "...") if len(r.question) > 37 else r.question
            print(
                f"{i:<4}{q_short:<38}{r.faithfulness:>8.2f}{r.answer_relevance:>8.2f}{r.context_recall:>8.2f}"
            )

        print("\n--- AGGREGATE STATISTICS ---")
        print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
        print("-" * 50)
        for metric in ["faithfulness", "answer_relevance", "context_recall"]:
            vals = [getattr(r, metric) for r in results]
            print(f"{metric:<22}{np.mean(vals):>8.3f}{min(vals):>8.3f}{max(vals):>8.3f}")


def run_exercise_4(store: SimpleRAGStore) -> None:
    print("\n" + "=" * 60)
    print("EXERCISE 4: RAGEvalDashboard (20 Test Cases -> CSV & Table)")
    print("=" * 60)

    # 20 test cases berbasis corpus
    base_cases = [
        ("What prevents LLM hallucinations in RAG?", "Grounding answers strictly in retrieved context prevents hallucinations."),
        ("What is ChromaDB used for?", "ChromaDB is a local persistent vector database for storing embeddings."),
        ("Why do we chunk documents before embedding?", "Chunking splits long documents into small pieces that fit token limits."),
        ("What is Hybrid Search?", "Hybrid search combines BM25 keyword search with dense vector retrieval."),
        ("How does Reciprocal Rank Fusion work?", "RRF merges ranked lists using 1/(k + rank) without score normalization."),
        ("What does Self-Query retrieval do?", "Self-query uses an LLM to extract metadata filters from natural language."),
        ("When is Multi-Hop RAG needed?", "Multi-hop RAG is needed when answering requires multiple iterative retrieval steps."),
        ("What metrics evaluate RAG quality?", "Faithfulness, answer relevance, and context recall evaluate RAG quality."),
        ("How does SummaryMemory save tokens?", "SummaryMemory compresses older conversation turns into a short summary."),
        ("When does HyDE help retrieval most?", "HyDE helps when short queries do not match long document embedding spaces."),
    ]
    # Duplikasi variasi pertanyaan agar genap 20 test cases sesuai instruksi soal
    test_cases = [
        {"question": q, "ground_truth": gt}
        for q, gt in (base_cases + [(f"Explain: {q}", gt) for q, gt in base_cases])
    ]

    dashboard = RAGEvalDashboard(store)
    results = dashboard.evaluate_cases(test_cases)
    dashboard.save_to_csv(results, filepath="rag_eval_20.csv")
    dashboard.print_report(results)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    sample_corpus = [
        {"id": "doc_1", "text": "Grounding LLM answers strictly in retrieved context prevents hallucinations.", "metadata": {"doc_id": "doc_1", "chunk_index": 0}},
        {"id": "doc_2", "text": "ChromaDB is an open-source persistent vector database ideal for local RAG development.", "metadata": {"doc_id": "doc_2", "chunk_index": 0}},
        {"id": "doc_3", "text": "Chunking splits long documents into smaller semantic pieces with overlap to fit token limits.", "metadata": {"doc_id": "doc_3", "chunk_index": 0}},
        {"id": "doc_4", "text": "Hybrid search blends sparse BM25 keyword matching with dense vector similarity using alpha.", "metadata": {"doc_id": "doc_4", "chunk_index": 0}},
        {"id": "doc_5", "text": "Reciprocal Rank Fusion (RRF) merges multiple ranked lists using 1/(k + rank) without score normalization.", "metadata": {"doc_id": "doc_5", "chunk_index": 0}},
        {"id": "doc_6", "text": "Self-query retrieval uses an LLM to extract structured metadata filters like year or author from natural language.", "metadata": {"doc_id": "doc_6", "chunk_index": 0}},
        {"id": "doc_7", "text": "Multi-hop reasoning performs iterative retrieval steps guided by LLM follow-up queries for complex questions.", "metadata": {"doc_id": "doc_7", "chunk_index": 0}},
        {"id": "doc_8", "text": "RAG evaluation frameworks measure faithfulness, answer relevance, and context recall using LLM-as-judge.", "metadata": {"doc_id": "doc_8", "chunk_index": 0}},
        {"id": "doc_9", "text": "SummaryMemory compresses older conversation turns into a running summary to reduce input token costs.", "metadata": {"doc_id": "doc_9", "chunk_index": 0}},
        {"id": "doc_10", "text": "HyDE generates a hypothetical answer passage first so short queries match dense document embeddings better.", "metadata": {"doc_id": "doc_10", "chunk_index": 0}},
    ]

    rag_store = SimpleRAGStore()
    rag_store.add_documents(sample_corpus)

    run_exercise_1(rag_store)
    run_exercise_2()
    run_exercise_3(sample_corpus, rag_store)
    run_exercise_4(rag_store)

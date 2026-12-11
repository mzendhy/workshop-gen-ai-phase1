import os
import json
import time
import uuid
import random
import sqlite3
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from contextlib import contextmanager
from typing import Optional, Any

import httpx
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# KONFIGURASI OPENROUTER (Sesuai .env Phase Sebelumnya)
# ==========================================
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)
JUDGE_MODEL = "openai/gpt-4o-mini"  # Bisa diganti ke "meta-llama/llama-3.1-70b-instruct"

# Setup Structured Logging (dari 20.2)
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("module_20_exercises")

app = FastAPI(title="Module 20 Exercises - Evaluation & Observability")


# ==========================================
# HELPER: LLM-AS-JUDGE (Dari 20.4)
# ==========================================
@dataclass
class EvalScore:
    score: float
    reasoning: str
    passed: bool


def judge(system: str, user: str) -> EvalScore:
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    score = float(data.get("score", 0.0))
    return EvalScore(score=score, reasoning=data.get("reasoning", ""), passed=score >= 0.7)


def eval_faithfulness(answer: str, context: str) -> EvalScore:
    return judge(
        system='Score whether the answer is grounded in context (0.0-1.0). Return JSON: {"score": float, "reasoning": "one sentence"}',
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_answer_relevance(question: str, answer: str) -> EvalScore:
    return judge(
        system='Score how well the answer addresses the question (0.0-1.0). Return JSON: {"score": float, "reasoning": "one sentence"}',
        user=f"Question: {question}\n\nAnswer: {answer}",
    )


def eval_hallucination(answer: str, context: str) -> EvalScore:
    return judge(
        system='Check for facts NOT in context. 1.0 = no hallucination, 0.0 = hallucination found. Return JSON: {"score": float, "reasoning": "one sentence"}',
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


# ==========================================
# LATIHAN 1: Tracer pada Endpoint RAG FastAPI
# ==========================================
@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    attributes: dict = field(default_factory=dict)
    status: str = "ok"

    @property
    def duration_ms(self) -> float:
        return round((self.end_time - self.start_time) * 1000, 2) if self.end_time else 0.0

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
        }


class Tracer:
    def __init__(self):
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str, trace_id: str, parent_id: Optional[str] = None, **attrs):
        s = Span(name=name, trace_id=trace_id, parent_id=parent_id, attributes=dict(attrs))
        try:
            yield s
        except Exception as e:
            s.status = "error"
            s.attributes["error"] = str(e)
            raise
        finally:
            s.end_time = time.perf_counter()
            self.spans.append(s)
            log.info(json.dumps(s.to_dict()))


tracer = Tracer()


@app.post("/v1/rag/traced")
async def traced_rag_endpoint(question: str):
    tid = str(uuid.uuid4())[:8]
    with tracer.span("rag_request", trace_id=tid, question=question[:50]) as root:
        # 1. Span Embedding
        with tracer.span("embedding", trace_id=tid, parent_id=root.span_id) as emb_span:
            time.sleep(0.05)  # Simulasi embedding
            emb_span.attributes["model"] = "text-embedding-3-small"

        # 2. Span Retrieval
        with tracer.span("retrieval", trace_id=tid, parent_id=root.span_id) as ret_span:
            docs = ["RAG menggabungkan retrieval dan generasi LLM.", "OpenRouter menyediakan akses ke berbagai model LLM."]
            ret_span.attributes["chunks_found"] = len(docs)

        # 3. Span Reranking
        with tracer.span("reranking", trace_id=tid, parent_id=root.span_id) as rerank_span:
            top_doc = docs[0]
            rerank_span.attributes["top_score"] = 0.92

        # 4. Span Generation (Memanggil OpenRouter)
        with tracer.span("generation", trace_id=tid, parent_id=root.span_id) as gen_span:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                max_tokens=150,
                messages=[
                    {"role": "system", "content": f"Jawab singkat berdasarkan konteks: {top_doc}"},
                    {"role": "user", "content": question},
                ],
            )
            answer = resp.choices[0].message.content
            gen_span.attributes["tokens"] = resp.usage.total_tokens if resp.usage else 0

    return {"trace_id": tid, "answer": answer}


# ==========================================
# LATIHAN 2: Automated Nightly Evaluation Job
# ==========================================
def run_nightly_eval_job(db_path: str = "eval_data.db", slack_webhook_url: Optional[str] = None):
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE IF NOT EXISTS conversations (question TEXT, context TEXT, answer TEXT)")
    
    # Insert data dummy jika tabel masih kosong untuk pengujian
    if conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0:
        conn.executemany(
            "INSERT INTO conversations VALUES (?, ?, ?)",
            [
                ("Apa itu RAG?", "RAG adalah Retrieval-Augmented Generation.", "RAG adalah teknik Retrieval-Augmented Generation."),
                ("Siapa presiden pertama RI?", "Soekarno adalah presiden pertama Indonesia.", "Presiden pertama Indonesia adalah Soekarno."),
            ],
        )
        conn.commit()

    rows = conn.execute("SELECT question, context, answer FROM conversations LIMIT 50").fetchall()
    conn.close()

    results = []
    for q, ctx, ans in rows:
        results.append({
            "question": q,
            "faithfulness": eval_faithfulness(ans, ctx).score,
            "answer_relevance": eval_answer_relevance(q, ans).score,
            "hallucination": eval_hallucination(ans, ctx).score,
        })

    avg_scores = {
        k: round(sum(r[k] for r in results) / len(results), 3)
        for k in ["faithfulness", "answer_relevance", "hallucination"]
    }

    # Simpan ke file JSON bertanggal
    filename = f"nightly_eval_{datetime.now().strftime('%Y-%m-%d')}.json"
    with open(filename, "w") as f:
        json.dump({"summary": avg_scores, "details": results}, f, indent=2)
    print(f"Hasil evaluasi malam disimpan ke {filename}: {avg_scores}")

    # Kirim notifikasi Slack jika ada skor di bawah 0.75
    low_metrics = {k: v for k, v in avg_scores.items() if v < 0.75}
    if low_metrics and slack_webhook_url:
        httpx.post(slack_webhook_url, json={"text": f"⚠️ Alert Evaluasi Malam! Skor rendah terdeteksi: {low_metrics}"})


# ==========================================
# LATIHAN 3: HallucinationMonitor (Sampling 10% & 7-Day Rate)
# ==========================================
class HallucinationMonitor:
    def __init__(self, db_path: str = "monitoring.db"):
        self.db_path = db_path
        conn = sqlite3.connect(self.db_path)
        conn.execute("CREATE TABLE IF NOT EXISTS hallucination_logs (ts REAL, score REAL, is_hallucinated INT)")
        conn.commit()
        conn.close()

    def maybe_evaluate(self, answer: str, context: str, sample_rate: float = 0.10):
        # Sampling acak 10%
        if random.random() > sample_rate:
            return None
        res = eval_hallucination(answer, context)
        is_hallucinated = 1 if not res.passed else 0
        conn = sqlite3.connect(self.db_path)
        conn.execute("INSERT INTO hallucination_logs VALUES (?, ?, ?)", (time.time(), res.score, is_hallucinated))
        conn.commit()
        conn.close()
        return res


monitor = HallucinationMonitor()


@app.get("/monitoring/hallucination-rate")
def get_hallucination_rate():
    seven_days_ago = time.time() - (7 * 86400)
    conn = sqlite3.connect(monitor.db_path)
    row = conn.execute(
        "SELECT COUNT(*), SUM(is_hallucinated) FROM hallucination_logs WHERE ts >= ?",
        (seven_days_ago,),
    ).fetchone()
    conn.close()
    total, hallucinated = row[0] or 0, row[1] or 0
    rate = round(hallucinated / total, 4) if total > 0 else 0.0
    return {"days": 7, "sampled_responses": total, "hallucination_rate": rate}


# ==========================================
# LATIHAN 4: Cost Attribution System
# ==========================================
PRICING_PER_1M = {
    "openai/gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "meta-llama/llama-3.1-70b-instruct": {"input": 0.52, "output": 0.75},
}


class CostTracker:
    def __init__(self, db_path: str = "cost_attribution.db"):
        self.db_path = db_path
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS usage_costs (session_id TEXT, model TEXT, input_tokens INT, output_tokens INT, cost_usd REAL, date_str TEXT)"
        )
        conn.commit()
        conn.close()

    def record(self, session_id: str, model: str, input_tokens: int, output_tokens: int):
        rates = PRICING_PER_1M.get(model, {"input": 0.15, "output": 0.60})
        cost = (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000
        today = datetime.now().strftime("%Y-%m-%d")
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO usage_costs VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, model, input_tokens, output_tokens, cost, today),
        )
        conn.commit()
        conn.close()


cost_tracker = CostTracker()


@app.get("/analytics/cost")
def get_session_cost(session_id: str):
    conn = sqlite3.connect(cost_tracker.db_path)
    total = conn.execute(
        "SELECT SUM(cost_usd) FROM usage_costs WHERE session_id = ?", (session_id,)
    ).fetchone()[0]
    conn.close()
    return {"session_id": session_id, "total_cost_usd": round(total or 0.0, 6)}


@app.get("/analytics/cost/daily")
def get_daily_cost():
    thirty_days_ago = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    conn = sqlite3.connect(cost_tracker.db_path)
    rows = conn.execute(
        "SELECT date_str, SUM(cost_usd) FROM usage_costs WHERE date_str >= ? GROUP BY date_str ORDER BY date_str",
        (thirty_days_ago,),
    ).fetchall()
    conn.close()
    return {"daily_costs": [{"date": r[0], "total_cost_usd": round(r[1], 6)} for r in rows]}


# ==========================================
# BLOK EKSEKUSI DEMO
# ==========================================
if __name__ == "__main__":
    print("=== Menjalankan Demo Latihan Modul 20 (OpenRouter) ===")
    
    # Test Latihan 2 (Evaluasi Malam)
    run_nightly_eval_job()

    # Test Latihan 3 (Simulasi sampling 100% agar langsung terlihat di DB)
    monitor.maybe_evaluate(
        answer="Python dibuat oleh Guido van Rossum.",
        context="Python dirilis pertama kali pada tahun 1991 oleh Guido van Rossum.",
        sample_rate=1.0,
    )
    print("Hallucination Rate 7 Hari:", get_hallucination_rate())

    # Test Latihan 4 (Catat & cek biaya sesi)
    cost_tracker.record(session_id="sess_001", model=JUDGE_MODEL, input_tokens=450, output_tokens=120)
    print("Biaya Sesi sess_001:", get_session_cost("sess_001"))
    print("Biaya Harian:", get_daily_cost())

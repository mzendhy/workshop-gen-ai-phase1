import os, json
from openai import OpenAI
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Disesuaikan untuk menggunakan OpenRouter seperti phase sebelumnya
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# Model OpenRouter (bisa diganti ke "meta-llama/llama-3.1-70b-instruct")
EVAL_MODEL = "openai/gpt-4o-mini"


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info


def evaluate_faithfulness(answer: str, context: str) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    response = client.chat.completions.create(
        model=EVAL_MODEL,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def evaluate_answer_relevance(question: str, answer: str) -> float:
    """Score how well the answer addresses the question."""
    response = client.chat.completions.create(
        model=EVAL_MODEL,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how well the answer addresses the question. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nAnswer: {answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def evaluate_context_recall(context: str, ground_truth: str) -> float:
    """Score whether the context contains the key information from ground truth."""
    response = client.chat.completions.create(
        model=EVAL_MODEL,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how much of the ground truth information is present in the context. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Ground truth: {ground_truth}\n\nContext: {context}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def run_rag_eval(test_cases: list[dict], pipeline) -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        # Mengambil isi teks chunk (jika tidak ada key 'text', fallback ke 'doc_id')
        context = "\n\n".join(c.get("text", c.get("doc_id", "")) for c in output["sources"])

        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"])
        context_recall = evaluate_context_recall(context, case["ground_truth"])

        results.append(
            RAGEvalResult(
                question=case["question"],
                answer=output["answer"],
                context=context,
                ground_truth=case["ground_truth"],
                faithfulness=faithfulness,
                answer_relevance=answer_relevance,
                context_recall=context_recall,
            )
        )
    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(
            f"{metric:<22}{sum(scores)/len(scores):>8.3f}"
            f"{min(scores):>8.3f}{max(scores):>8.3f}"
        )
    print(f"\nTotal evaluated: {len(results)} questions")


# ── Contoh Pengujian (Mock Pipeline agar skrip bisa langsung di-run) ──
if __name__ == "__main__":
    class MockRAGPipeline:
        def query(self, question: str) -> dict:
            mock_db = {
                "What does RAG stand for?": {
                    "answer": "RAG stands for Retrieval-Augmented Generation, which connects LLMs to external knowledge bases.",
                    "sources": [
                        {
                            "doc_id": "doc_1",
                            "text": "RAG stands for Retrieval-Augmented Generation. It connects LLMs to external knowledge bases at inference time.",
                        }
                    ],
                },
                "What is Reciprocal Rank Fusion?": {
                    "answer": "Reciprocal Rank Fusion (RRF) merges multiple ranked lists without requiring score normalisation.",
                    "sources": [
                        {
                            "doc_id": "doc_2",
                            "text": "Reciprocal Rank Fusion (RRF) merges ranked lists from multiple sources without requiring score normalisation.",
                        }
                    ],
                },
            }
            return mock_db.get(question, {"answer": "No answer.", "sources": []})

    sample_test_cases = [
        {
            "question": "What does RAG stand for?",
            "ground_truth": "RAG stands for Retrieval-Augmented Generation and connects LLMs to external knowledge bases.",
        },
        {
            "question": "What is Reciprocal Rank Fusion?",
            "ground_truth": "RRF is a method to merge multiple ranked retrieval lists without score normalisation.",
        },
    ]

    print("Running RAG Evaluation via OpenRouter...\n")
    mock_pipeline = MockRAGPipeline()
    eval_results = run_rag_eval(sample_test_cases, mock_pipeline)
    print_eval_report(eval_results)

from __future__ import annotations
import os, sys, json, time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Callable

# Menghubungkan ke poin 20.4 agar bisa import RAGEvalCase & run_eval_suite
CURRENT_DIR = Path(__file__).resolve().parent
POIN_20_4_DIR = CURRENT_DIR.parent / "poin_20_4_llm_as_judge_evaluation"
sys.path.append(str(POIN_20_4_DIR))

from llm_judge import RAGEvalCase, run_eval_suite


@dataclass
class RegressionTestCase:
    id: str
    input: dict          # request payload
    expected: dict       # expected keys/values in response
    eval_fns: list[str]  # names of eval functions to run


class RegressionSuite:
    """
    Run a fixed set of test cases against the current app.
    Compare scores to a baseline to detect regressions.
    """
    def __init__(self, baseline_path: str | Path | None = None):
        if baseline_path is None:
            baseline_path = CURRENT_DIR / "baselines" / "eval_baseline.json"
        self.baseline_path = Path(baseline_path)
        self._baseline = self._load_baseline()

    def _load_baseline(self) -> dict:
        if self.baseline_path.exists():
            return json.loads(self.baseline_path.read_text(encoding="utf-8"))
        return {}

    def save_baseline(self, results: dict) -> None:
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        self._baseline = results
        print(f"Baseline saved to {self.baseline_path}")

    def compare_to_baseline(self, current: dict, threshold: float = 0.05) -> list[dict]:
        """
        Flag any metric that dropped by more than `threshold` vs baseline.
        Returns list of regressions.
        """
        regressions = []
        for metric, current_score in current.get("summary", {}).items():
            if metric == "n":
                continue
            baseline_score = self._baseline.get("summary", {}).get(metric)
            if baseline_score is None:
                continue
            drop = baseline_score - current_score
            if drop > threshold:
                regressions.append({
                    "metric": metric,
                    "baseline": baseline_score,
                    "current": current_score,
                    "drop": round(drop, 4),
                })
        return regressions


def run_regression_check(
    pipeline_fn: Callable[[str], dict],
    test_cases: list[dict],
    suite: RegressionSuite,
) -> bool:
    """
    Returns True if no regressions detected.
    Each test_case: {"question": str, "context": str, "ground_truth": str}
    """
    eval_cases = []
    for tc in test_cases:
        result = pipeline_fn(tc["question"])
        context = "\n\n".join(s["text"] for s in result.get("sources", []))
        eval_cases.append(RAGEvalCase(
            question=tc["question"],
            context=context or tc.get("context", ""),
            answer=result.get("answer", ""),
            ground_truth=tc["ground_truth"],
        ))

    current_results = run_eval_suite(eval_cases)
    regressions = suite.compare_to_baseline(current_results)

    if regressions:
        print("REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"  {r['metric']}: {r['baseline']:.3f} -> {r['current']:.3f} (drop: {r['drop']:.3f})")
        return False

    print(f"No regressions. Scores: {current_results['summary']}")
    return True


# ── Contoh eksekusi agar muncul output saat di-run ───────────────────────────
if __name__ == "__main__":
    test_cases = [
        {
            "question": "What is RAG?",
            "context": "Retrieval-Augmented Generation (RAG) combines information retrieval with LLM generation to answer questions using external knowledge.",
            "ground_truth": "RAG combines retrieval and LLM generation using external knowledge."
        },
        {
            "question": "What vector database is best for local development?",
            "context": "ChromaDB is an open-source embedding database with a simple Python API, ideal for local development.",
            "ground_truth": "ChromaDB is ideal for local development."
        }
    ]

    # Simulasi pipeline RAG versi bagus (v1)
    def good_rag_pipeline(question: str) -> dict:
        if "RAG" in question:
            return {
                "answer": "RAG combines information retrieval with LLM generation to answer questions using external knowledge.",
                "sources": [{"text": test_cases[0]["context"]}]
            }
        return {
            "answer": "ChromaDB is an open-source embedding database ideal for local development.",
            "sources": [{"text": test_cases[1]["context"]}]
        }

    # Simulasi pipeline RAG versi rusak/halusinasi setelah update prompt (v2)
    def degraded_rag_pipeline(question: str) -> dict:
        return {
            "answer": "I think it uses MySQL and was invented in 1995 for gaming.",
            "sources": [{"text": test_cases[0]["context"]}]
        }

    suite = RegressionSuite()

    # 1. Buat baseline awal dari versi v1 jika belum ada
    if not suite._baseline:
        print("1. Creating initial baseline from v1 pipeline...")
        initial_cases = [
            RAGEvalCase(
                question=tc["question"],
                context=tc["context"],
                answer=good_rag_pipeline(tc["question"])["answer"],
                ground_truth=tc["ground_truth"],
            )
            for tc in test_cases
        ]
        baseline_scores = run_eval_suite(initial_cases)
        suite.save_baseline(baseline_scores)
        print()

    # 2. Uji pipeline v1 (harus lolos / No regressions)
    print("2. Running regression check on good pipeline (v1)...")
    run_regression_check(good_rag_pipeline, test_cases, suite)
    print()

    # 3. Uji pipeline v2 yang rusak (harus mendeteksi REGRESSIONS DETECTED)
    print("3. Running regression check on degraded pipeline (v2)...")
    run_regression_check(degraded_rag_pipeline, test_cases, suite)

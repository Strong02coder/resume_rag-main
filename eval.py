import json
import time
from pathlib import Path

from rag_pipeline import ResumeRAG

EVAL_FILE = Path(__file__).parent / "eval_questions.json"
RESULTS_FILE = Path(__file__).parent / "eval_results.json"
RESUME_PATH = Path(__file__).parent / "data" / "resume.pdf"  # <-- point this at your resume


def load_eval_cases():
    with open(EVAL_FILE, "r") as f:
        return json.load(f)


def keyword_hit(text: str, keywords) -> bool:
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


def run_eval():
    if not RESUME_PATH.exists():
        print(f"Resume not found at {RESUME_PATH}.")
        print("Either place your resume PDF there, or edit RESUME_PATH in eval.py.")
        return

    cases = load_eval_cases()
    print(f"Loaded {len(cases)} test questions from {EVAL_FILE.name}")
    print(f"Indexing resume: {RESUME_PATH}\n")

    rag = ResumeRAG()
    num_chunks = rag.index_resume(str(RESUME_PATH))
    print(f"Indexed into {num_chunks} chunks.\n")

    retrieval_hits = 0
    answer_hits = 0
    results = []

    for case in cases:
        question = case["question"]
        keywords = case["expected_keywords"]

        start = time.time()
        result = rag.ask(question)
        elapsed = time.time() - start

        retrieved_text = " ".join(chunk["text"] for chunk in result.get("sources", []))
        r_hit = keyword_hit(retrieved_text, keywords)
        a_hit = keyword_hit(result["answer"], keywords)

        retrieval_hits += r_hit
        answer_hits += a_hit

        results.append({
            "question": question,
            "expected_keywords": keywords,
            "retrieval_hit": r_hit,
            "answer_hit": a_hit,
            "latency_sec": round(elapsed, 2),
            "mode": result.get("mode"),
            "answer": result["answer"],
        })

        status = "PASS" if a_hit else ("PARTIAL" if r_hit else "FAIL")
        print(f"[{status:7s}] ({elapsed:.2f}s) {question}")
        if not a_hit:
            print(f"          expected keywords: {keywords}")
            print(f"          got: {result['answer'][:150]}...")

    n = len(cases)
    print("\n--- Summary ---")
    print(f"Retrieval hit rate: {retrieval_hits}/{n} ({100 * retrieval_hits / n:.0f}%)")
    print(f"Answer hit rate:    {answer_hits}/{n} ({100 * answer_hits / n:.0f}%)")
    if retrieval_hits > answer_hits:
        print(
            "\nNote: retrieval found the right content more often than the final "
            "answer used it correctly — worth reviewing the generation prompt."
        )
    elif retrieval_hits < n:
        print(
            "\nNote: some questions never retrieved the right chunk — worth "
            "reviewing chunking strategy or resume section labels."
        )

    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to {RESULTS_FILE.name}")


if __name__ == "__main__":
    run_eval()

"""Ablation of retrieval strategies on the test set.

Usage: python -m evaluation.eval_retrieval [--testset evaluation/testset.jsonl]
Writes evaluation/results/retrieval.md and .json
"""
import argparse
import json
import os
import re
import time

from evaluation.metrics import aggregate
from evaluation.paths import EVAL_DIR, RESULTS_DIR
from ask_iiit.rag.retrieval import AdvancedRetriever, RetrievalConfig

CONFIGS = {
    "dense only":              dict(use_dense=True,  use_bm25=False, use_rerank=False),
    "bm25 only":               dict(use_dense=False, use_bm25=True,  use_rerank=False),
    "hybrid (RRF)":            dict(use_dense=True,  use_bm25=True,  use_rerank=False),
    "dense + rerank":          dict(use_dense=True,  use_bm25=False, use_rerank=True),
    "hybrid + rerank (full)":  dict(use_dense=True,  use_bm25=True,  use_rerank=True),
}


def load_testset(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def question_key(question: str) -> str:
    return re.sub(r"\W+", " ", question.casefold()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(EVAL_DIR / "testset.jsonl"))
    ap.add_argument("--k", type=int, default=5, help="docs returned per query")
    args = ap.parse_args()

    testset = load_testset(args.testset)
    base = AdvancedRetriever(config=RetrievalConfig(k=args.k))
    results = {}
    for name, overrides in CONFIGS.items():
        r = base.with_config(**overrides)
        rows, t0 = [], time.time()
        for ex in testset:
            rows.append((r.retrieve_ids(ex["question"]), set(ex["relevant_chunk_ids"])))
        metrics = aggregate(rows, ks=(1, 3, args.k))
        metrics["latency_ms/query"] = (time.time() - t0) / len(testset) * 1000
        results[name] = metrics
        print(name, {k: round(v, 3) for k, v in metrics.items()})

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "retrieval.json"), "w") as f:
        json.dump({"n_questions": len(testset), "results": results}, f, indent=2)

    cols = list(next(iter(results.values())).keys())
    lines = [f"Retrieval ablation ({len(testset)} questions)\n",
             "| config | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, m in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.3f}" if "latency" not in c else f"{m[c]:.0f}" for c in cols) + " |")
    with open(os.path.join(RESULTS_DIR, "retrieval.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()

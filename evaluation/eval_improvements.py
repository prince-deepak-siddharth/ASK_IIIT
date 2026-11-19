"""Compare retrieval settings on the development and held-out questions.

Usage: python -m evaluation.eval_improvements
"""
import json
from pathlib import Path
from time import perf_counter

from ask_iiit.rag.config import BGE_EMBED_MODEL, BGE_INDEX_DIR, BGE_RERANK_MODEL, INDEX_DIR
from ask_iiit.rag.retrieval import AdvancedRetriever, RetrievalConfig
from evaluation.eval_retrieval import load_testset, question_key
from evaluation.metrics import aggregate
from evaluation.paths import EVAL_DIR, RESULTS_DIR

K = 5
BASELINE = "MiniLM embeddings + hybrid + MiniLM reranker"
BGE_EMBEDDINGS = "BGE embeddings + hybrid + MiniLM reranker"
BGE_RERANKER = "BGE embeddings + hybrid + BGE reranker"


def validate_splits(splits, docs):
    questions, pages = {}, {}
    for label, examples in splits.items():
        if not examples:
            raise ValueError(f"The {label} split is empty")
        questions[label] = set()
        pages[label] = set()
        for example in examples:
            question = question_key(example["question"])
            if question in questions[label]:
                raise ValueError(f"Duplicate question in the {label} split: {example['question']}")
            questions[label].add(question)
            for cid in example["relevant_chunk_ids"]:
                if not 0 <= cid < len(docs) or docs[cid].metadata["chunk_id"] != cid:
                    raise ValueError(f"Unknown chunk ID {cid} in the {label} split")
                metadata = docs[cid].metadata
                pages[label].add((metadata["doc_name"], metadata["page"]))
    if questions["dev"] & questions["holdout"] or pages["dev"] & pages["holdout"]:
        raise ValueError("The dev and holdout splits share questions or source pages")


def evaluate(retriever, examples):
    start = perf_counter()
    rows = [
        (retriever.retrieve_ids(example["question"]), set(example["relevant_chunk_ids"]))
        for example in examples
    ]
    metrics = aggregate(rows, ks=(1, K))
    metrics["ms/query"] = (perf_counter() - start) / len(examples) * 1000
    return metrics


def evaluate_bge_rerank(bge, splits):
    settings = {BGE_RERANKER: {}}
    for weight in (1.5, 2.0, 3.0):
        settings[f"BGE reranker + BM25 weight {weight}, pool 30"] = {
            "bm25_weight": weight, "fetch_k": 30, "rerank_top_n": 30,
        }

    candidates = {}
    for name, overrides in settings.items():
        config = bge.with_config(**overrides).config
        candidates[name] = bge.with_config(
            **overrides, use_rerank=False, k=config.rerank_top_n,
        )
    scorer = bge.with_config(rerank_model=BGE_RERANK_MODEL)

    results = {name: {} for name in candidates}
    latency = {}
    for label, examples in splits.items():
        rows = {name: [] for name in candidates}
        start = perf_counter()
        for number, example in enumerate(examples, 1):
            query = example["question"]
            relevant = set(example["relevant_chunk_ids"])
            pools = {name: retriever.retrieve_ids(query) for name, retriever in candidates.items()}
            union = list(dict.fromkeys(cid for pool in pools.values() for cid in pool))
            scores = dict(zip(union, scorer.score_candidates(query, union))) if union else {}
            for name, pool in pools.items():
                # Stable sorting preserves each variant's fusion order for tied scores.
                ranked = sorted(pool, key=scores.__getitem__, reverse=True)
                rows[name].append((ranked[:K], relevant))
            if number % 10 == 0 or number == len(examples):
                print(f"BGE reranker {label} {number}/{len(examples)}", flush=True)

        latency[label] = (perf_counter() - start) / len(examples) * 1000
        for name, pairs in rows.items():
            results[name][label] = aggregate(pairs, ks=(1, K))
    return results, latency


def write_results(splits, results, shared_latency):
    dev_count = len(splits["dev"])
    holdout_count = len(splits["holdout"])
    output = Path(RESULTS_DIR)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_dev": dev_count,
        "n_holdout": holdout_count,
        "k": K,
        "results": results,
        "shared_bge_rerank_ms/query": shared_latency,
    }
    (output / "improvements.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Retrieval evaluation (dev n={dev_count}, holdout n={holdout_count}, k={K})",
        "",
        "| Variant | Dev MRR@5 | Dev Hit@1 | Dev Hit@5 | Holdout MRR@5 | Holdout Hit@1 | Holdout Hit@5 | Dev ms/query | Holdout ms/query |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, entry in results.items():
        dev, holdout = entry["dev"], entry["holdout"]
        metrics = [f"{values[key]:.3f}" for values in (dev, holdout) for key in ("MRR", "Hit@1", f"Hit@{K}")]
        times = [f"{values['ms/query']:.0f}" if "ms/query" in values else "—" for values in (dev, holdout)]
        lines.append("| " + " | ".join([name, *metrics, *times]) + " |")
    lines.extend([
        "",
        f"The four BGE reranker variants share scores. Evaluating all four took "
        f"{shared_latency['dev']:.0f} ms/query on dev and {shared_latency['holdout']:.0f} ms/query on holdout.",
    ])
    report = "\n".join(lines) + "\n"
    (output / "improvements.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    splits = {
        "dev": load_testset(str(EVAL_DIR / "testset.jsonl")),
        "holdout": load_testset(str(EVAL_DIR / "testset_holdout.jsonl")),
    }
    mini = AdvancedRetriever(INDEX_DIR, RetrievalConfig(k=K))
    validate_splits(splits, mini.docs)
    bge = AdvancedRetriever(BGE_INDEX_DIR, RetrievalConfig(k=K), embed_model=BGE_EMBED_MODEL)

    results = {}
    for name, retriever in ((BASELINE, mini), (BGE_EMBEDDINGS, bge)):
        results[name] = {label: evaluate(retriever, examples) for label, examples in splits.items()}
        print(f"Finished {name}", flush=True)

    reranked, shared_latency = evaluate_bge_rerank(bge, splits)
    results.update(reranked)
    references = {
        "BGE dense only": dict(use_bm25=False),
        "BM25 only": dict(use_dense=False),
        "BGE hybrid": {},
    }
    for name, overrides in references.items():
        retriever = bge.with_config(use_rerank=False, **overrides)
        results[name] = {label: evaluate(retriever, examples) for label, examples in splits.items()}

    write_results(splits, results, shared_latency)


if __name__ == "__main__":
    main()

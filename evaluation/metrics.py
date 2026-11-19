"""Pure-python retrieval metrics. `retrieved` is a ranked list of chunk ids,
`relevant` is the set of ground-truth chunk ids."""
import math


def hit_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    return float(any(i in relevant for i in retrieved[:k]))


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    top = retrieved[:k]
    return sum(i in relevant for i in top) / k if k else 0.0


def reciprocal_rank(retrieved: list[int], relevant: set[int]) -> float:
    for rank, i in enumerate(retrieved, start=1):
        if i in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    dcg = sum(1.0 / math.log2(r + 1) for r, i in enumerate(retrieved[:k], start=1) if i in relevant)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def aggregate(rows: list[tuple[list[int], set[int]]], ks=(1, 3, 5)) -> dict[str, float]:
    n = len(rows) or 1
    out = {"MRR": sum(reciprocal_rank(r, rel) for r, rel in rows) / n}
    for k in ks:
        out[f"Hit@{k}"] = sum(hit_at_k(r, rel, k) for r, rel in rows) / n
        out[f"Recall@{k}"] = sum(recall_at_k(r, rel, k) for r, rel in rows) / n
        out[f"nDCG@{k}"] = sum(ndcg_at_k(r, rel, k) for r, rel in rows) / n
    return out

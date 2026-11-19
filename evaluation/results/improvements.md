# Retrieval evaluation (dev n=80, holdout n=56, k=5)

| Variant | Dev MRR@5 | Dev Hit@1 | Dev Hit@5 | Holdout MRR@5 | Holdout Hit@1 | Holdout Hit@5 | Dev ms/query | Holdout ms/query |
|---|---|---|---|---|---|---|---|---|
| MiniLM embeddings + hybrid + MiniLM reranker | 0.679 | 0.588 | 0.800 | 0.629 | 0.589 | 0.714 | 572 | 603 |
| BGE embeddings + hybrid + MiniLM reranker | 0.672 | 0.575 | 0.800 | 0.657 | 0.607 | 0.768 | 621 | 632 |
| BGE embeddings + hybrid + BGE reranker | 0.704 | 0.600 | 0.850 | 0.631 | 0.518 | 0.786 | — | — |
| BGE reranker + BM25 weight 1.5, pool 30 | 0.705 | 0.613 | 0.825 | 0.640 | 0.536 | 0.786 | — | — |
| BGE reranker + BM25 weight 2.0, pool 30 | 0.705 | 0.613 | 0.825 | 0.640 | 0.536 | 0.786 | — | — |
| BGE reranker + BM25 weight 3.0, pool 30 | 0.705 | 0.613 | 0.825 | 0.640 | 0.536 | 0.786 | — | — |
| BGE dense only | 0.505 | 0.388 | 0.675 | 0.471 | 0.375 | 0.643 | 32 | 32 |
| BM25 only | 0.658 | 0.550 | 0.800 | 0.597 | 0.482 | 0.750 | 13 | 13 |
| BGE hybrid | 0.604 | 0.475 | 0.787 | 0.571 | 0.446 | 0.732 | 47 | 48 |

The four BGE reranker variants share scores. Evaluating all four took 6765 ms/query on dev and 6663 ms/query on holdout.

"""Advanced retrieval pipeline.

query -> [multi-query expansion] -> dense (FAISS) + sparse (BM25) -> RRF fusion
      -> cross-encoder rerank -> top-k

Every stage can be toggled via RetrievalConfig so evaluation can ablate them.
"""
import json
import os
import re
from dataclasses import dataclass, replace
from typing import Callable, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from ask_iiit.rag.config import DEFAULT_RERANK_MODEL, EMBED_MODEL, INDEX_DIR
from ask_iiit.rag.indexing import make_embeddings

_RERANKERS: dict = {}  # shared cache so clones/configs reuse loaded models


@dataclass(frozen=True)
class RetrievalConfig:
    use_dense: bool = True
    use_bm25: bool = True
    use_rerank: bool = True
    use_multi_query: bool = False   # needs an `expand_fn` (LLM call)
    k: int = 4                      # final number of docs returned
    fetch_k: int = 20               # candidates per retriever before fusion
    rerank_top_n: int = 20          # candidates passed to the cross-encoder
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    rerank_model: str = DEFAULT_RERANK_MODEL


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class AdvancedRetriever:
    def __init__(self, index_dir: str = INDEX_DIR, config: Optional[RetrievalConfig] = None,
                 expand_fn: Optional[Callable[[str], list[str]]] = None, *,
                 embed_model: str = EMBED_MODEL):
        from rank_bm25 import BM25Okapi

        self.config = config or RetrievalConfig()
        self.expand_fn = expand_fn

        embeddings = make_embeddings(embed_model)
        self.db = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)

        self.docs: list[Document] = []
        with open(os.path.join(index_dir, "chunks.jsonl"), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                self.docs.append(Document(page_content=row["page_content"], metadata=row["metadata"]))
        self.bm25 = BM25Okapi([_tokenize(d.page_content) for d in self.docs])

    def with_config(self, **overrides) -> "AdvancedRetriever":
        """Cheap clone sharing the loaded index/models but with a different config."""
        clone = object.__new__(AdvancedRetriever)
        clone.__dict__.update(self.__dict__)
        clone.config = replace(self.config, **overrides)
        return clone

    # -- stages ---------------------------------------------------------------
    @property
    def reranker(self):
        name = self.config.rerank_model
        if name not in _RERANKERS:
            from sentence_transformers import CrossEncoder
            _RERANKERS[name] = CrossEncoder(name)
        return _RERANKERS[name]

    def _dense(self, query: str) -> list[int]:
        hits = self.db.similarity_search(query, k=self.config.fetch_k)
        return [d.metadata["chunk_id"] for d in hits]

    def _sparse(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(_tokenize(query))
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[: self.config.fetch_k]
        return [self.docs[i].metadata["chunk_id"] for i in order if scores[i] > 0]

    def _rrf(self, ranked_lists: list[tuple[list[int], float]]) -> list[int]:
        fused: dict[int, float] = {}
        for ids, weight in ranked_lists:
            for rank, cid in enumerate(ids):
                fused[cid] = fused.get(cid, 0.0) + weight / (self.config.rrf_k + rank + 1)
        return sorted(fused, key=fused.get, reverse=True)

    def _by_id(self, cid: int) -> Document:
        return self.docs[cid]  # chunk_id == position in self.docs

    def score_candidates(self, query: str, candidates: list[int]):
        pairs = [(query, self._by_id(cid).metadata["raw_text"]) for cid in candidates]
        return self.reranker.predict(pairs)

    # -- public API -----------------------------------------------------------
    def retrieve_ids(self, query: str) -> list[int]:
        c = self.config
        queries = [query]
        if c.use_multi_query and self.expand_fn:
            try:
                queries += [q for q in self.expand_fn(query) if q and q != query]
            except Exception as e:  # expansion is best-effort
                print(f"Multi-query expansion failed: {e}")

        lists: list[tuple[list[int], float]] = []
        for q in queries:
            if c.use_dense:
                lists.append((self._dense(q), c.dense_weight))
            if c.use_bm25:
                lists.append((self._sparse(q), c.bm25_weight))
        candidates = self._rrf(lists)

        if c.use_rerank and candidates:
            candidates = candidates[: c.rerank_top_n]
            scores = self.score_candidates(query, candidates)
            candidates = [i for _, i in sorted(zip(scores, candidates), key=lambda t: t[0], reverse=True)]
        return candidates[: c.k]

    def retrieve(self, query: str) -> list[Document]:
        return [self._by_id(i) for i in self.retrieve_ids(query)]

    # LangChain-style alias so it can drop in for `retriever.invoke(...)`
    def invoke(self, query: str) -> list[Document]:
        return self.retrieve(query)

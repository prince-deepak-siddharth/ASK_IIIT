"""End-to-end answer quality with an LLM judge.

For each test question: retrieve with the full pipeline -> generate with the agent's
answer prompt -> judge on
  - faithfulness:      is every claim in the answer supported by the retrieved context? (1-5)
  - answer_correctness: does the answer match the reference answer? (1-5)
  - context_relevance: is the retrieved context useful for the question? (1-5)
Also reports retrieval hit@k of the pipeline.

Usage: python -m evaluation.eval_generation [--limit 50]
"""
import argparse
import json
import os
import time

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from evaluation.eval_retrieval import load_testset
from evaluation.paths import EVAL_DIR, RESULTS_DIR
from evaluation.llm import GEN_MODEL, call_json, get_llm
from ask_iiit.rag.retrieval import AdvancedRetriever, RetrievalConfig

JUDGE_PROMPT = """You are a strict evaluator of a RAG question-answering system.

Question: {question}
Reference answer: {reference}

Retrieved context:
\"\"\"{context}\"\"\"

System answer:
\"\"\"{answer}\"\"\"

Score each from 1 (worst) to 5 (best):
- faithfulness: every claim in the system answer is supported by the retrieved context (an honest "I don't have that information" is faithful).
- answer_correctness: the system answer agrees with the reference answer on the key facts.
- context_relevance: the retrieved context contains the information needed to answer the question.

Respond ONLY with JSON: {{"faithfulness": n, "answer_correctness": n, "context_relevance": n, "reason": "one sentence"}}"""

GEN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer the user's question based *only* on the retrieved context. "
               "If the context is empty or irrelevant, state that you do not have the information."),
    ("user", "Context:\n{context}\n\nQuestion:\n{query}"),
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(EVAL_DIR / "testset.jsonl"))
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between questions (rate limits)")
    args = ap.parse_args()

    testset = load_testset(args.testset)[: args.limit]
    retriever = AdvancedRetriever(config=RetrievalConfig(k=4))
    gen_chain = GEN_PROMPT | ChatGroq(model=GEN_MODEL, temperature=0) | StrOutputParser()
    judge = get_llm()

    rows, hits = [], 0
    for i, ex in enumerate(testset, 1):
        ids = retriever.retrieve_ids(ex["question"])
        docs = [retriever.docs[j] for j in ids]
        context = "\n\n".join(d.metadata["raw_text"] for d in docs)
        answer = gen_chain.invoke({"context": context, "query": ex["question"]})
        scores = call_json(judge, JUDGE_PROMPT.format(
            question=ex["question"], reference=ex["reference_answer"], context=context, answer=answer))
        hit = any(j in ex["relevant_chunk_ids"] for j in ids)
        hits += hit
        rows.append({"question": ex["question"], "answer": answer, "reference": ex["reference_answer"],
                     "retrieval_hit": hit, **scores})
        print(f"[{i}/{len(testset)}] hit={hit} F={scores.get('faithfulness')} "
              f"C={scores.get('answer_correctness')} R={scores.get('context_relevance')}")
        time.sleep(args.pause)

    def mean(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return sum(vals) / len(vals) if vals else float("nan")

    summary = {"n": len(rows), "retrieval_hit@4": hits / len(rows),
               "faithfulness": mean("faithfulness"), "answer_correctness": mean("answer_correctness"),
               "context_relevance": mean("context_relevance")}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "generation.json"), "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2, ensure_ascii=False)
    print("\nSUMMARY", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

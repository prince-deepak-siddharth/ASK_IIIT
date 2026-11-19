"""Synthesize an evaluation set: sample chunks, have an LLM write a question that
only that chunk answers, plus a reference answer. Ground truth = the source chunk id.

Usage: python -m evaluation.generate_testset --n 100
Review/edit evaluation/testset.jsonl by hand afterwards - synthetic sets are a starting point.
"""
import argparse
import json
import random

from evaluation.llm import call_json, get_llm
from ask_iiit.rag.config import CHUNKS_FILE
from evaluation.paths import EVAL_DIR

OUT = str(EVAL_DIR / "testset.jsonl")

PROMPT = """You are building a test set for a question-answering system about IIITDM Jabalpur (an Indian institute).
Below is a passage from an official document. Write ONE question a student might realistically ask that
can be answered using ONLY this passage, and the correct answer.

Rules:
- The question must be self-contained: no "this passage", "the document", "the text above".
- Include specific names/numbers/terms so the question is unambiguous.
- If the passage is just boilerplate, a table of contents or has no useful facts, return {{"skip": true}}.
- The answer must be short (1-3 sentences) and fully supported by the passage.

Passage (from {doc}):
\"\"\"{text}\"\"\"

Respond ONLY with JSON: {{"question": "...", "answer": "..."}} or {{"skip": true}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    candidates = [c for c in chunks if len(c["metadata"]["raw_text"]) > 300]
    random.Random(args.seed).shuffle(candidates)

    llm = get_llm()
    kept = []
    for c in candidates:
        if len(kept) >= args.n:
            break
        m = c["metadata"]
        try:
            out = call_json(llm, PROMPT.format(doc=m["doc_name"], text=m["raw_text"]))
        except Exception as e:
            print(f"skip chunk {m['chunk_id']}: {e}")
            continue
        if out.get("skip") or not out.get("question") or not out.get("answer"):
            continue
        kept.append({
            "question": out["question"],
            "reference_answer": out["answer"],
            "relevant_chunk_ids": [m["chunk_id"]],
            "doc_name": m["doc_name"],
        })
        print(f"[{len(kept)}/{args.n}] {out['question']}")

    with open(OUT, "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(kept)} examples to {OUT}")


if __name__ == "__main__":
    main()

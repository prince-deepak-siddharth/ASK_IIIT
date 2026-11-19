"""Build the advanced index: FAISS (dense) + chunks.jsonl (used for BM25 / evaluation).

Usage:  python -m rag.indexing
"""
import json
import os
import re

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ask_iiit.rag.config import CHUNKS_FILE, DATA_PATH, EMBED_MODEL, INDEX_DIR


CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
MIN_CHUNK_CHARS = 80  # drop near-empty chunks (page numbers, headers)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)   # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_chunks() -> list[Document]:
    loader = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)
    pages = loader.load()
    if not pages:
        raise SystemExit(f"No PDFs found in {DATA_PATH}")
    for p in pages:
        p.page_content = clean_text(p.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""],
    )
    chunks = [c for c in splitter.split_documents(pages) if len(c.page_content) >= MIN_CHUNK_CHARS]

    # The crawled site PDF repeats nav/boilerplate pages; drop exact duplicate chunks.
    seen, unique = set(), []
    for c in chunks:
        key = " ".join(c.page_content.split()).lower()
        if key not in seen:
            seen.add(key)
            unique.append(c)
    print(f"Removed {len(chunks) - len(unique)} duplicate chunks")
    chunks = unique

    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
        c.metadata["doc_name"] = os.path.basename(c.metadata.get("source", ""))
        # Contextual header: prepend doc name so embeddings/BM25 know where a chunk comes from.
        c.metadata["raw_text"] = c.page_content
        c.page_content = f"[{c.metadata['doc_name']}]\n{c.page_content}"
    return chunks


def make_embeddings(model_name: str = EMBED_MODEL):
    """bge models need an instruction prefix on *queries* (not passages)."""
    kwargs = {}
    if "bge" in model_name.lower():
        kwargs["query_encode_kwargs"] = {
            "normalize_embeddings": True,
            "prompt": "Represent this sentence for searching relevant passages: ",
        }
    return HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True}, **kwargs)


def reindex(src_dir: str, out_dir: str, model_name: str):
    """Re-embed the *same* chunks with another model (chunk ids stay identical, so test sets remain valid)."""
    import shutil
    docs = []
    with open(os.path.join(src_dir, "chunks.jsonl"), encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(Document(page_content=row["page_content"], metadata=row["metadata"]))
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(os.path.join(src_dir, "chunks.jsonl"), os.path.join(out_dir, "chunks.jsonl"))
    FAISS.from_documents(docs, make_embeddings(model_name)).save_local(out_dir)
    print(f"Re-embedded {len(docs)} chunks with {model_name} -> {out_dir}")


def main():
    chunks = build_chunks()
    print(f"Built {len(chunks)} chunks")
    os.makedirs(INDEX_DIR, exist_ok=True)

    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"page_content": c.page_content, "metadata": c.metadata}) + "\n")

    embeddings = make_embeddings(EMBED_MODEL)
    FAISS.from_documents(chunks, embeddings).save_local(INDEX_DIR)
    print(f"Saved FAISS index + chunks to {INDEX_DIR}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reindex-from", help="existing index dir whose chunks.jsonl is re-embedded")
    ap.add_argument("--out", default=INDEX_DIR)
    ap.add_argument("--model", default=EMBED_MODEL)
    a = ap.parse_args()
    if a.reindex_from:
        reindex(a.reindex_from, a.out, a.model)
    else:
        main()

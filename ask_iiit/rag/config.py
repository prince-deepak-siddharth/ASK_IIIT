from pathlib import Path

# Project root = parent of the `ask_iiit` package, so paths work from any working directory.
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = str(ROOT / "data")
INDEX_DIR = str(ROOT / "vectorstore" / "advanced_index")
CHUNKS_FILE = INDEX_DIR + "/chunks.jsonl"
LEGACY_INDEX_DIR = str(ROOT / "vectorstore" / "faiss_index2")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE_EMBED_MODEL = "BAAI/bge-base-en-v1.5"
BGE_INDEX_DIR = str(ROOT / "vectorstore" / "bge_index")
BGE_RERANK_MODEL = "BAAI/bge-reranker-base"

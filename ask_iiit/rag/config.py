from pathlib import Path

# Project root = parent of the `ask_iiit` package, so paths work from any working directory.
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = str(ROOT / "data")
INDEX_DIR = str(ROOT / "vectorstore" / "advanced_index")
CHUNKS_FILE = INDEX_DIR + "/chunks.jsonl"
LEGACY_INDEX_DIR = str(ROOT / "vectorstore" / "faiss_index2")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"

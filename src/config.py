from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
VECTOR_DB_DIR = ROOT_DIR / "vector_db"
RESULTS_DIR = ROOT_DIR / "results"
DEMO_DIR = ROOT_DIR / "demo_examples"

SOURCE_FOLDERS = [
    DATA_DIR / "raw_docs",
    DATA_DIR / "teleqna",
    DATA_DIR / "3gpp_rel16",
    DATA_DIR / "3gpp_rel18",
    DATA_DIR / "oran",
    DATA_DIR / "simu5g",
    DATA_DIR / "generic_telecom_docs",
]

COLLECTION_NAME = "sentient_ran_x_docs"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# RTX 4050-safe default. Keep 3B disabled unless you confirm VRAM headroom.
DEFAULT_TELE_LLM = "AliMaatouk/Llama-3.2-1B-Tele-it"
OPTIONAL_TELE_LLM_3B = "AliMaatouk/Llama-3.2-3B-Tele-it"
ENABLE_3B_MODEL = False

TOP_K_RETRIEVAL = 20
TOP_K_RERANK = 5
MAX_CONTEXT_CHARS = 9000
MAX_NEW_TOKENS = 384
INTERACTIVE_MAX_NEW_TOKENS = 160
GENERATION_MAX_SECONDS = 90

TARGET_KPIS = {
    "MRR": 0.75,
    "Top-k Accuracy": 0.85,
    "Accuracy": 0.80,
    "Recall": 0.85,
    "Faithfulness": 0.90,
}

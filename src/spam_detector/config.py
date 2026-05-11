"""
Constantes partagées entre le notebook et les modules Python.
Modifiez ici, ça se propage partout.
"""
from pathlib import Path

# ── Chemins ───────────────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).resolve().parents[2]   # racine du repo
DATA_RAW      = ROOT_DIR / "data" / "raw"
DATA_RAW.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR   = ROOT_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Dataset ───────────────────────────────────────────────────────────────────
DATA_FILE     = DATA_RAW / "spam.csv"
LABEL_COL     = "label"
TEXT_COL      = "text"
POSITIVE_CLASS = "spam"   # classe positive (1)

# ── Split ─────────────────────────────────────────────────────────────────────
TEST_SIZE  = 0.10
VAL_SIZE   = 0.10
RANDOM_SEED = 42

# ── TF-IDF baseline ───────────────────────────────────────────────────────────
TFIDF_MAX_FEATURES = 8_000
TFIDF_NGRAM_RANGE  = (1, 2)
DENSE_EPOCHS       = 15
DENSE_BATCH_SIZE   = 64
DENSE_LR           = 1e-3

# ── DistilBERT ────────────────────────────────────────────────────────────────
BERT_MODEL_NAME = "distilbert-base-uncased"
BERT_MAX_LEN    = 128
BERT_BATCH_SIZE = 32
BERT_EPOCHS     = 4
BERT_LR         = 3e-4
BERT_WARMUP_RATIO = 0.1

# ── Inférence ─────────────────────────────────────────────────────────────────
DEFAULT_THRESHOLD = 0.5

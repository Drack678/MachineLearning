"""Global configuration, paths, and clinical task constants for Workshop 6.1."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SRC_DIR: Path = Path(__file__).resolve().parent
W6_ROOT: Path = SRC_DIR.parent
REPO_ROOT: Path = W6_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from shared.config import (  # noqa: E402
    SEED,
    UNK_INDEX,
    UNK_TOKEN,
    W1_DIR,
    W2_BEST_CHECKPOINT,
    W4_DIR,
    WINDOW_SIZE,
)
from shared.config import (
    VOCAB_FILE as W1_VOCAB_FILE,
)

# Workshop 6.1 isolated directories (never mutates W1-W5)
DATA_DIR: Path = W6_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CHECKPOINTS_DIR: Path = W6_ROOT / "checkpoints"
REPORTS_DIR: Path = W6_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
INTERP_DIR: Path = REPORTS_DIR / "interpretability"
TESTS_DIR: Path = W6_ROOT / "tests"

RAW_MTSAMPLES_CSV: Path = RAW_DIR / "mtsamples.csv"
RAW_CHECKSUMS_FILE: Path = RAW_DIR / "CHECKSUMS.txt"
MEDICAL_VOCAB_FILE: Path = DATA_DIR / "medical_vocab.json"
MEDICAL_SPLITS_FILE: Path = DATA_DIR / "medical_splits.json"

W1_CHECKPOINTS_DIR: Path = W1_DIR / "checkpoints"
W4_AE_CHECKPOINT: Path = W4_DIR / "checkpoints" / "ae_best.pt"
W4_VAE_CHECKPOINT: Path = W4_DIR / "checkpoints" / "vae_best.pt"

# Pinned public open mirrors for MTSamples (CC0 / Kaggle public clinical transcriptions)
MTSAMPLES_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/socd06/medical-nlp/master/data/mtsamples.csv",
    "https://huggingface.co/datasets/rungalileo/medical_transcription_40/resolve/main/mtsamples.csv",
)

# Consolidated Top-5 clinical specialties (high-support, clinically distinct, >=200 notes each)
# Grouping closely related surgical/medical labels ensures well-powered val/test sets
# and prevents 0-sample class starvation in stratified grouped splits.
TOP5_SPECIALTIES: tuple[str, ...] = (
    "Surgery",
    "Consult - History and Phy.",
    "Cardiovascular / Pulmonary",
    "Orthopedic",
    "Radiology",
)

# Binary clinical triage definition (Task A2):
# Positive (1) = Procedural / Surgical intervention specialties
# Negative (0) = Conservative / Diagnostic / Non-surgical specialties
SURGICAL_PROCEDURAL_SPECIALTIES: frozenset[str] = frozenset(
    {
        "Surgery",
        "Orthopedic",
        "Neurosurgery",
        "Urology",
        "Obstetrics / Gynecology",
        "ENT - Otolaryngology",
        "Ophthalmology",
        "Cosmetic / Plastic Surgery",
        "Bariatrics",
        "Podiatry",
        "Dentistry",
    }
)

# Split ratios (strictly grouped by deduplicated normalized text cluster)
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
CV_FOLDS: int = 5

# Character LM & multi-chunk document classification defaults
LM_WINDOW_SIZE: int = WINDOW_SIZE  # 80, exact match to W2 CharTransformer max_len
LM_STRIDE: int = 40
DEFAULT_CHUNKS_PER_DOC: int = 8
MAX_CHUNKS_PER_DOC: int = 16


def ensure_dirs() -> None:
    """Create all isolated Workshop 6.1 output directories."""
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        CHECKPOINTS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        INTERP_DIR,
        TESTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def read_medical_vocab(path: Path = MEDICAL_VOCAB_FILE) -> dict[str, Any]:
    """Load the medical character vocabulary fitted strictly on W6.1 train split."""
    if not path.exists():
        raise FileNotFoundError(
            f"Medical vocab not found at {path}. Run medical_preprocessing.py first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = [
    "CHECKPOINTS_DIR",
    "CV_FOLDS",
    "DATA_DIR",
    "DEFAULT_CHUNKS_PER_DOC",
    "FIGURES_DIR",
    "INTERP_DIR",
    "LM_STRIDE",
    "LM_WINDOW_SIZE",
    "MAX_CHUNKS_PER_DOC",
    "MEDICAL_SPLITS_FILE",
    "MEDICAL_VOCAB_FILE",
    "MTSAMPLES_URLS",
    "PROCESSED_DIR",
    "RAW_CHECKSUMS_FILE",
    "RAW_DIR",
    "RAW_MTSAMPLES_CSV",
    "REPO_ROOT",
    "REPORTS_DIR",
    "SEED",
    "SRC_DIR",
    "SURGICAL_PROCEDURAL_SPECIALTIES",
    "TEST_RATIO",
    "TESTS_DIR",
    "TOP5_SPECIALTIES",
    "TRAIN_RATIO",
    "UNK_INDEX",
    "UNK_TOKEN",
    "VAL_RATIO",
    "W1_CHECKPOINTS_DIR",
    "W1_VOCAB_FILE",
    "W2_BEST_CHECKPOINT",
    "W4_AE_CHECKPOINT",
    "W4_VAE_CHECKPOINT",
    "W6_ROOT",
    "WINDOW_SIZE",
    "ensure_dirs",
    "read_medical_vocab",
]

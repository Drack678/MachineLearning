"""Data contract, zero-leakage, and vocabulary invariant tests for Workshop 6.1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

W6_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = W6_ROOT.parent
for _p in (REPO_ROOT, W6_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import (  # noqa: E402
    MEDICAL_VOCAB_FILE,
    PROCESSED_DIR,
    TOP5_SPECIALTIES,
    W1_VOCAB_FILE,
)

from shared.config import verify_data_invariants  # noqa: E402


def test_w1_invariants_untouched() -> None:
    res = verify_data_invariants()
    assert res["vocab_size"] == 76
    assert res["total_characters"] == 1129


def test_zero_cluster_leakage_across_splits() -> None:
    tr = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    s_tr = set(tr["text_cluster_id"])
    s_va = set(va["text_cluster_id"])
    s_te = set(te["text_cluster_id"])

    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_te) == 0
    assert len(s_va & s_te) == 0
    assert (va["cv_fold"] == -1).all()
    assert (te["cv_fold"] == -1).all()
    assert set(tr["cv_fold"].unique()) == {0, 1, 2, 3, 4}


def test_all_top5_and_binary_classes_present_in_all_splits() -> None:
    for split_name in ("train", "val", "test"):
        df = pd.read_parquet(PROCESSED_DIR / f"{split_name}.parquet")
        assert df["transcription"].isna().sum() == 0
        assert set(df["y_binary"].unique()) == {0, 1}
        top5 = df[df["y_top5"] >= 0]
        assert set(top5["y_top5"].unique()) == set(range(len(TOP5_SPECIALTIES)))
        counts = top5["y_top5"].value_counts()
        assert int(counts.min()) >= 10, f"Class starvation in {split_name}: {counts.to_dict()}"


def test_medical_vocab_preserves_w1_prefix_and_includes_digits() -> None:
    w1 = json.loads(W1_VOCAB_FILE.read_text(encoding="utf-8"))
    med = json.loads(MEDICAL_VOCAB_FILE.read_text(encoding="utf-8"))

    assert med["itos"][:76] == w1["itos"], "First 76 indices must match W1 vocab exactly!"
    assert med["size"] > 76
    for digit in "0123456789":
        assert digit in med["stoi"], f"Missing digit {digit} in medical_vocab.json"
    for sym in ("/", "%"):
        assert sym in med["stoi"], f"Missing clinical symbol {sym} in medical_vocab.json"

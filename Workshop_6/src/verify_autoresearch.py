"""Fast deterministic Autoresearch Verify script (<10s) for Workshop 6.1 Phase 3.

Outputs a single scalar SCORE=<float> on validation without touching the held-out test set.
Penalizes any regression below clinical F1-macro (0.80) or binary sensitivity (0.85) floors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
W6_ROOT = SRC_DIR.parent
REPO_ROOT = W6_ROOT.parent
for _p in (REPO_ROOT, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import CHECKPOINTS_DIR, PROCESSED_DIR, SEED, read_medical_vocab  # noqa: E402
from medical_models import MedicalCharTransformerClassifier  # noqa: E402
from shared.checkpoints import load_checkpoint  # noqa: E402
from shared.device import resolve_device, seed_everything  # noqa: E402
from transfer import ClinicalDocChunkDataset, predict_classifier  # noqa: E402


def verify_champion(device: torch.device, seed: int = SEED) -> float:
    seed_everything(seed)
    med_vocab = read_medical_vocab()
    va_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")

    # Evaluate Task A1 (Top-5) Hybrid Champion
    va5 = va_df[va_df["y_top5"] >= 0].reset_index(drop=True)
    sd5, meta5 = load_checkpoint(CHECKPOINTS_DIR / "w6_polished_nn_task_a1_top5.pt", device="cpu")
    nn5 = MedicalCharTransformerClassifier(**meta5["hparams"])
    nn5.load_state_dict(sd5)
    nn5 = nn5.to(device).eval()

    ds5 = ClinicalDocChunkDataset(
        va5["transcription"].tolist(), va5["y_top5"].to_numpy(), med_vocab["stoi"],
        n_chunks=int(meta5["n_chunks"]), jitter=False, seed=seed,
    )
    lg5, y5 = predict_classifier(nn5, DataLoader(ds5, batch_size=64, shuffle=False), device)
    p_nn5 = softmax(lg5 / float(meta5["temperature_nn"]), axis=1)

    tf5 = joblib.load(CHECKPOINTS_DIR / "w6_polished_tfidf_task_a1_top5.joblib")
    p_tf5 = softmax(np.log(np.clip(tf5.predict_proba(va5["transcription"].tolist()), 1e-6, 1.0)) / float(meta5["temperature_tfidf"]), axis=1)
    a5 = float(meta5["hybrid_alpha_nn"])
    p_hyb5 = a5 * p_nn5 + (1.0 - a5) * p_tf5
    pred5 = p_hyb5.argmax(axis=1)
    acc5 = float(accuracy_score(y5, pred5))
    f1_5 = float(f1_score(y5, pred5, average="macro"))

    # Evaluate Task A2 (Binary) Hybrid Champion sensitivity floor
    sd2, meta2 = load_checkpoint(CHECKPOINTS_DIR / "w6_polished_nn_task_a2_binary.pt", device="cpu")
    nn2 = MedicalCharTransformerClassifier(**meta2["hparams"])
    nn2.load_state_dict(sd2)
    nn2 = nn2.to(device).eval()
    ds2 = ClinicalDocChunkDataset(
        va_df["transcription"].tolist(), va_df["y_binary"].to_numpy(), med_vocab["stoi"],
        n_chunks=int(meta2["n_chunks"]), jitter=False, seed=seed,
    )
    lg2, y2 = predict_classifier(nn2, DataLoader(ds2, batch_size=64, shuffle=False), device)
    p_nn2 = softmax(lg2 / float(meta2["temperature_nn"]), axis=1)
    tf2 = joblib.load(CHECKPOINTS_DIR / "w6_polished_tfidf_task_a2_binary.joblib")
    p_tf2 = softmax(np.log(np.clip(tf2.predict_proba(va_df["transcription"].tolist()), 1e-6, 1.0)) / float(meta2["temperature_tfidf"]), axis=1)
    a2 = float(meta2["hybrid_alpha_nn"])
    p_hyb2 = a2 * p_nn2 + (1.0 - a2) * p_tf2
    pred2 = p_hyb2.argmax(axis=1)
    acc2 = float(accuracy_score(y2, pred2))
    sens2 = float(recall_score(y2, pred2, pos_label=1))

    mean_acc = 0.5 * (acc5 + acc2)
    penalty = 2.0 * max(0.0, 0.80 - f1_5) + 2.0 * max(0.0, 0.85 - sens2)
    score = mean_acc - penalty
    print(
        f"val_a1_acc={acc5:.4f} val_a1_f1={f1_5:.4f} val_a2_acc={acc2:.4f} "
        f"val_a2_sens={sens2:.4f} SCORE={score:.6f}"
    )
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description="Autoresearch Verify command for Workshop 6.1")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    device, _ = resolve_device(args.device)
    verify_champion(device, seed=args.seed)


if __name__ == "__main__":
    main()

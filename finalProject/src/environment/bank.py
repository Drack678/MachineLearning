"""Candidate bank: every sentence an agent can see, with precomputed perception features.

A bank exists per split (train / val / test / unseen). Entries are real MTSamples sentences
plus synthetic or corrupted variants:

=============  ================================================  =====================
source         how it is produced                                defect (hidden label)
=============  ================================================  =====================
real           sentence of a document                            none / coherence*
lm             sampled from the W2 char-LM (W5 synthetic data)    fluency
typo           real sentence + character noise                   fluency
dose           real sentence with a 10x / unit dosing error (W6)  factuality
typo_subtle    lighter character noise (robustness test)          fluency
dose_subtle    2x dosing error (robustness test)                  factuality
=============  ================================================  =====================

\\* a real sentence is a *coherence* defect when it comes from another specialty than the
report being written. Labels are never shown to the writer; editors and the evaluator only
learn them through their rewards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BANK_DIR
from src.utils import read_json

HAND_FEATURES: tuple[str, ...] = (
    "len_norm", "digit_ratio", "upper_ratio", "punct_ratio",
    "has_dose", "n_dose", "dose_max_absz", "dose_unit_unseen", "dose_support", "info",
)
DEEP_FLUENCY: tuple[str, ...] = ("lm_nll_mean", "lm_nll_max", "lm_nll_std", "lm_nll_q90", "lm_surprising",
                                  "ae_recon_ce")
CLASSICAL_FLUENCY: tuple[str, ...] = ("ngram_nll", "oov_rate")
FEATURE_BLOCKS = ("rep_deep", "rep_classical", "flu_deep", "flu_classical", "hand", "spec_prob")


@dataclass
class CandidateBank:
    split: str
    entries: pd.DataFrame
    blocks: dict[str, np.ndarray]
    norm: dict[str, dict[str, list[float]]]
    # derived lookups
    by_doc: dict[int, np.ndarray] = field(default_factory=dict)
    pools: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    case_docs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    def __post_init__(self) -> None:
        self.n = len(self.entries)
        self.source = self.entries["source"].to_numpy()
        self.specialty = self.entries["specialty"].to_numpy()
        self.doc = self.entries["doc_id"].to_numpy()
        self.info = self.blocks["hand"][:, HAND_FEATURES.index("info")].copy()
        self.std_blocks = {k: self._standardize(k, v) for k, v in self.blocks.items()}
        self.unit_rep = {
            k: self.blocks[k] / (np.linalg.norm(self.blocks[k], axis=1, keepdims=True) + 1e-8)
            for k in ("rep_deep", "rep_classical", "spec_prob")
        }
        real = self.entries[self.entries["source"] == "real"]
        self.by_doc = {
            int(d): g.sort_values("position").index.to_numpy()
            for d, g in real.groupby("doc_id")
        }
        for (spec, src), g in self.entries.groupby(["specialty", "source"]):
            self.pools[(spec, src)] = g.index.to_numpy()
        self.specialties = tuple(sorted(self.entries["specialty"].unique()))

    def _standardize(self, name: str, x: np.ndarray) -> np.ndarray:
        mu = np.asarray(self.norm[name]["mean"], dtype=np.float32)
        sd = np.asarray(self.norm[name]["std"], dtype=np.float32)
        return ((x - mu) / sd).astype(np.float32)

    def eligible_cases(self, min_sentences: int, specialties: tuple[str, ...] | None = None) -> np.ndarray:
        docs = [
            d for d, idx in self.by_doc.items()
            if len(idx) >= min_sentences + 2
            and (specialties is None or self.specialty[idx[0]] in specialties)
        ]
        return np.asarray(sorted(docs), dtype=int)

    def pool(self, specialty: str, source: str) -> np.ndarray:
        return self.pools.get((specialty, source), np.zeros(0, dtype=int))

    # ------------------------------------------------------------------ io
    def save(self, directory: Path = BANK_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.entries.to_parquet(directory / f"{self.split}_entries.parquet", index=False)
        np.savez_compressed(directory / f"{self.split}_features.npz", **self.blocks)

    @classmethod
    def load(cls, split: str, directory: Path = BANK_DIR) -> CandidateBank:
        entries_path = directory / f"{split}_entries.parquet"
        if not entries_path.exists():
            raise FileNotFoundError(f"{entries_path} missing - run `python -m src.pretrain` first.")
        entries = pd.read_parquet(entries_path)
        with np.load(directory / f"{split}_features.npz") as data:
            blocks = {k: data[k] for k in FEATURE_BLOCKS}
        norm = read_json(directory / "normalization.json")
        return cls(split=split, entries=entries, blocks=blocks, norm=norm)


def fit_normalization(blocks: dict[str, np.ndarray]) -> dict[str, dict[str, list[float]]]:
    """Feature standardization statistics, computed on the TRAIN bank only."""
    stats = {}
    for k, v in blocks.items():
        sd = v.std(0)
        stats[k] = {"mean": v.mean(0).tolist(), "std": np.where(sd < 1e-6, 1.0, sd).tolist()}
    return stats
